"""Run DBSCAN with matched train-fitted LM/MOM controls on Wine and Optdigits.

DBSCAN is fitted only on the training features. Since sklearn DBSCAN has no
predict method, this adapter assigns a held-out point to its nearest training
core point when that point lies within the fitted epsilon; otherwise it emits
-1 as abstention. This explicit extension is scored with coverage and full
mapped accuracy and is not described as canonical DBSCAN inference.
"""
from __future__ import annotations

import hashlib
import importlib.metadata
import json
import os
import platform
import resource
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
from run_real_data_protocol_v3 import DATASETS, SEEDS, VARIANTS, _augment, _dataset_split
from scipy.spatial.distance import cdist
from sklearn.cluster import DBSCAN
from sklearn.neighbors import NearestNeighbors

from lmoment_lifelong.benchmark_protocol import run_adapter
from lmoment_lifelong.metrics import discovery_report

ROOT = Path(__file__).resolve().parents[1]
METHOD = "DBSCAN"
ALGORITHM_ID = "CL-06"
REFERENCE = "sklearn.cluster.DBSCAN; held-out assignment uses a declared nearest-core extension"
MIN_SAMPLES = 5
EPS_QUANTILE = 0.90


def _applicability() -> dict:
    result = {}
    for variant in VARIANTS:
        if variant == "ORIGINAL":
            cls, rationale = "reference", "unmodified Euclidean DBSCAN estimator"
        elif variant.startswith("LM"):
            cls, rationale = "augment", "train-fitted L-moment weighted features; DBSCAN objective unchanged"
        elif variant.startswith("MOM"):
            cls, rationale = "control", "train-fitted ordinary central-moment weighted features"
        else:
            cls, rationale = "control", "unweighted standardized signed-power feature control"
        result[variant] = {"class": cls, "rationale": rationale}
    return result


def _calibrated_epsilon(train: np.ndarray, min_samples: int, quantile: float) -> float:
    """Label-free k-distance rule, with self counted as sklearn DBSCAN does."""
    if len(train) < min_samples:
        raise ValueError("DBSCAN training set is smaller than min_samples")
    neighbors = NearestNeighbors(n_neighbors=min_samples, metric="euclidean").fit(train)
    distances, _ = neighbors.kneighbors(train)
    epsilon = float(np.quantile(distances[:, -1], quantile))
    if not np.isfinite(epsilon) or epsilon <= 0:
        positive = distances[:, -1][distances[:, -1] > 0]
        if not len(positive):
            raise ValueError("Cannot calibrate DBSCAN epsilon on a constant training set")
        epsilon = float(np.median(positive))
    return epsilon


def _assign_to_training_cores(model: DBSCAN, test: np.ndarray) -> np.ndarray:
    """Nearest-core out-of-sample extension; abstain beyond fitted epsilon."""
    predictions = np.full(len(test), -1, dtype=np.int64)
    if not len(model.core_sample_indices_):
        return predictions
    distances = cdist(test, model.components_, metric="euclidean")
    nearest = np.argmin(distances, axis=1)
    nearest_distance = distances[np.arange(len(test)), nearest]
    covered = nearest_distance <= float(model.eps)
    core_labels = model.labels_[model.core_sample_indices_]
    predictions[covered] = core_labels[nearest[covered]]
    return predictions


def _runner(data, seed, configuration, variants):
    del seed
    train, test = data["train_features"], data["test_features"]
    output = {}
    for variant in variants:
        train_variant, test_variant = _augment(train, test, variant)
        epsilon = _calibrated_epsilon(
            train_variant, configuration["min_samples"], configuration["epsilon_quantile"]
        )
        model = DBSCAN(
            eps=epsilon,
            min_samples=configuration["min_samples"],
            metric="euclidean",
            algorithm="auto",
        ).fit(train_variant)
        predictions = _assign_to_training_cores(model, test_variant)
        intervention_active = variant != "ORIGINAL"
        if intervention_active:
            added = train_variant[:, train.shape[1]:]
            intervention_active = bool(added.size and np.any(np.abs(added) > 1e-12))
            active_feature_count = int(np.sum(np.std(added, axis=0) > 1e-12)) if added.size else 0
            feature_delta_l1 = float(np.mean(np.abs(added))) if added.size else 0.0
        else:
            active_feature_count = 0
            feature_delta_l1 = 0.0
        output[variant] = {
            "output": {
                "predictions": predictions,
                "epsilon": float(epsilon),
                "mechanism_active": intervention_active,
                "active_feature_count": active_feature_count,
                "feature_delta_l1": feature_delta_l1,
                "training_cluster_count": len(set(model.labels_) - {-1}),
                "training_noise_count": int(np.sum(model.labels_ == -1)),
                "training_core_count": len(model.core_sample_indices_),
                "training_noise_fraction": float(np.mean(model.labels_ == -1)),
            },
            "mechanism_active": intervention_active,
            "mechanism_inactive_reason": (
                "unchanged DBSCAN reference" if variant == "ORIGINAL" else
                "fitted augmented coordinates were all zero"
            ) if not intervention_active else None,
        }
    return output


def _scorer(variant, output, evaluator):
    config = {
        "min_samples": MIN_SAMPLES,
        "epsilon_quantile": EPS_QUANTILE,
        "epsilon_rule": "training-only quantile of distance to the fifth nearest sample, including self",
        "metric": "euclidean",
        "test_assignment": "nearest fitted core point within epsilon, otherwise abstain -1",
    }
    report = discovery_report(
        evaluator["test_labels"], output["predictions"], streaming=False,
        mechanism_active=bool(output["mechanism_active"]),
        mechanism_reason=("unchanged DBSCAN reference" if variant == "ORIGINAL" else
                          "fitted augmented coordinates were all zero"),
        config=config,
        baseline_config=config,
    )
    return {
        **report,
        **report["discovery"],
        "prequential_status": report["prequential"]["status"],
        "prequential_reason": report["prequential"]["reason"],
        "epsilon": float(output["epsilon"]),
        "active_feature_count": int(output["active_feature_count"]),
        "feature_delta_l1": float(output["feature_delta_l1"]),
        "training_cluster_count": int(output["training_cluster_count"]),
        "training_noise_count": int(output["training_noise_count"]),
        "training_noise_fraction": float(output["training_noise_fraction"]),
        "training_core_count": int(output["training_core_count"]),
    }


def _source_sha256() -> str:
    digest = hashlib.sha256()
    paths = (
        Path(__file__).resolve(),
        ROOT / "experiments/run_real_data_protocol_v3.py",
        ROOT / "src/lmoment_lifelong/benchmark_protocol.py",
        ROOT / "src/lmoment_lifelong/metrics.py",
        ROOT / "src/lmoment_lifelong/statistics.py",
    )
    for path in paths:
        digest.update(str(path.relative_to(ROOT)).encode())
        digest.update(b"\0")
        digest.update(path.read_bytes())
    return digest.hexdigest()


def main():
    import argparse

    argparse.ArgumentParser(description=__doc__).parse_args()
    started = time.time()
    source_revision = subprocess.check_output(
        ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True
    ).strip()
    source_sha = _source_sha256()
    records, datasets = [], {}
    for dataset in DATASETS:
        for seed in SEEDS:
            train, test, test_labels, metadata = _dataset_split(dataset, seed)
            datasets.setdefault(dataset, {
                key: metadata[key] for key in (
                    "dataset_id", "dataset_source", "dataset_source_url", "dataset_docs",
                    "dataset_shape", "feature_sha256", "source_file_receipts",
                    "preprocessing", "split", "training_rows_used", "training_subset_policy",
                )
            })
            configuration = {
                "dataset": dataset,
                "split_seed": seed,
                "method": METHOD,
                "metric": "euclidean",
                "min_samples": MIN_SAMPLES,
                "epsilon_quantile": EPS_QUANTILE,
                "epsilon_calibration": "quantile of training-only distance to min_samples-th nearest sample, including self",
                "heldout_assignment": "nearest fitted core sample within epsilon; otherwise abstain",
                "variant_set": list(VARIANTS),
                "train_samples": len(train),
                "test_samples": len(test),
                "test_labels_access": "evaluator-only scoring; never passed to DBSCAN or epsilon calibration",
            }
            record = run_adapter(
                experiment_id="dbscan_realdata_v1",
                algorithm_id=f"{dataset.upper()}:{ALGORITHM_ID}",
                method=METHOD,
                reference_implementation=REFERENCE,
                applicability=_applicability(),
                runner=_runner,
                scorer=_scorer,
                data={"train_features": train, "test_features": test},
                evaluator_data={"test_labels": test_labels},
                seed=seed,
                configuration=configuration,
                source_revision=source_revision,
                adapter_source_sha256=source_sha,
            )
            record["dataset_id"] = dataset
            record["family"] = "density_based_clustering"
            records.append(record)

    payload = {
        "schema": 1,
        "experiment_id": "dbscan_realdata_v1",
        "status": "two_dataset_three_seed_exploratory_pilot_not_confirmatory",
        "source_revision": source_revision,
        "adapter_source_sha256": source_sha,
        "python": sys.version,
        "platform": platform.platform(),
        "execution_resources": {
            "device": "CPU", "gpu_used": False,
            "logical_cpu_count": os.cpu_count(),
            "process_peak_rss_kib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        },
        "numpy": np.__version__,
        "scipy": importlib.metadata.version("scipy"),
        "scikit_learn": importlib.metadata.version("scikit-learn"),
        "seeds": list(SEEDS),
        "variants": list(VARIANTS),
        "methods": [{"algorithm_id": ALGORITHM_ID, "method": METHOD,
                     "reference": REFERENCE}],
        "datasets": datasets,
        "interpretation_notes": [
            "The fitted training estimator is sklearn DBSCAN; epsilon is calibrated by the same predeclared, label-free 90th-percentile fifth-neighbor rule for every feature variant.",
            "sklearn DBSCAN has no predict method. The held-out nearest-core assignment is an explicit wrapper: assign to the nearest fitted core point within epsilon, else emit abstention -1.",
            "Held-out labels are evaluator-only. Coverage and full mapped accuracy include every held-out row; covered ARI/NMI are also reported.",
            "Static batch evaluation has prequential status not_applicable; no causal streaming claim is made.",
            "LM5/LM10/MOM5/MOM10/NAIVE change train-fitted feature geometry and the same label-free epsilon rule is reapplied; this is an augmentation study, not a replacement of DBSCAN's density-connectivity definition.",
        ],
        "limitations": [
            "Only Wine and Optdigits are included, with three split seeds and no hyperparameter search or confirmatory inference.",
            "The nearest-core prediction extension is not part of sklearn DBSCAN and can differ from alternative inductive extensions.",
            "The single epsilon quantile rule is not independently tuned and may be inappropriate for data with varying density.",
            "The generic moment feature map is not a canonical DBSCAN adaptation; any differences are conditional on this declared mapping and calibration rule.",
            "No large-scale, variable-density, or non-Euclidean density clustering benchmarks are included.",
        ],
        "records": records,
        "started_unix": started,
    }
    result_path = ROOT / "results/dbscan_realdata_v1/protocol_runs.json"
    manifest_path = ROOT / "docs/evidence/dbscan-real-v1/manifest.json"
    if result_path.exists() or manifest_path.exists():
        raise FileExistsError("Versioned DBSCAN v1 evidence already exists")
    result_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    result_path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    manifest = {
        "experiment_id": payload["experiment_id"],
        "status": payload["status"],
        "source_revision": source_revision,
        "adapter_source_sha256": source_sha,
        "result_path": str(result_path.relative_to(ROOT)),
        "result_bytes": result_path.stat().st_size,
        "result_sha256": hashlib.sha256(result_path.read_bytes()).hexdigest(),
        "dataset_count": len(datasets),
        "method_count": 1,
        "seed_count": len(SEEDS),
        "logical_run_count": sum(len(record["observations"]) for record in records),
        "variant_observation_count": sum(len(record["observations"]) for record in records),
        "not_applicable_count": sum(
            observation["status"] == "not_applicable"
            for record in records for observation in record["observations"]
        ),
        "started_unix": started,
    }
    manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
