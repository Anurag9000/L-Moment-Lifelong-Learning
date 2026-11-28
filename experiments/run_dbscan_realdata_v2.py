"""DBSCAN follow-up with label-free training silhouette/coverage epsilon choice.

This is a new experiment version after the q90 fifth-neighbor rule in v1
produced one cluster in every cell. It retains the same sklearn DBSCAN
reference, feature variants, data splits, and nearest-core held-out extension.
Candidate epsilon values are selected using training features only by
maximizing silhouette times training coverage among nondegenerate partitions.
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
import run_dbscan_realdata_v1 as v1
from sklearn.cluster import DBSCAN
from sklearn.metrics import silhouette_score
from sklearn.neighbors import NearestNeighbors

from lmoment_lifelong.benchmark_protocol import run_adapter
from lmoment_lifelong.metrics import discovery_report

ROOT = Path(__file__).resolve().parents[1]
SELECTION_QUANTILES = tuple(np.round(np.arange(0.1, 0.91, 0.1), 1))
SELECTION_OBJECTIVE = "training silhouette among non-noise samples multiplied by training coverage"


def _select_epsilon(train: np.ndarray, *, min_samples: int, seed: int) -> tuple[float, dict]:
    """Select epsilon without labels; invalid/single-cluster candidates cannot win."""
    if len(train) < min_samples:
        raise ValueError("DBSCAN training set is smaller than min_samples")
    neighbors = NearestNeighbors(n_neighbors=min_samples, metric="euclidean").fit(train)
    distances, _ = neighbors.kneighbors(train)
    k_distances = distances[:, -1]
    candidates = []
    for quantile in SELECTION_QUANTILES:
        epsilon = float(np.quantile(k_distances, quantile))
        if not np.isfinite(epsilon) or epsilon <= 0:
            continue
        model = DBSCAN(eps=epsilon, min_samples=min_samples, metric="euclidean").fit(train)
        labels = model.labels_
        covered = labels != -1
        covered_count = int(covered.sum())
        cluster_count = len(set(labels[covered]))
        silhouette = None
        score = None
        if 2 <= cluster_count < covered_count:
            silhouette = float(silhouette_score(
                train[covered], labels[covered],
                sample_size=min(500, covered_count), random_state=seed,
            ))
            score = float(silhouette * covered_count / len(train))
        candidates.append({
            "quantile": float(quantile),
            "epsilon": epsilon,
            "training_cluster_count": cluster_count,
            "training_coverage": float(covered_count / len(train)),
            "training_silhouette_nonnoise": silhouette,
            "selection_score": score,
        })
    eligible = [item for item in candidates if item["selection_score"] is not None]
    if eligible:
        selected = max(eligible, key=lambda item: (
            item["selection_score"], item["training_coverage"], -item["quantile"]
        ))
        fallback = False
    else:
        positive = k_distances[k_distances > 0]
        if not len(positive):
            raise ValueError("Cannot select DBSCAN epsilon on a constant training set")
        selected = {
            "quantile": None,
            "epsilon": float(np.median(positive)),
            "training_cluster_count": 0,
            "training_coverage": 0.0,
            "training_silhouette_nonnoise": None,
            "selection_score": None,
        }
        fallback = True
    return float(selected["epsilon"]), {
        "selected_candidate": selected,
        "candidate_diagnostics": candidates,
        "fallback_no_valid_partition": fallback,
        "objective": SELECTION_OBJECTIVE,
    }


def _runner(data, seed, configuration, variants):
    train, test = data["train_features"], data["test_features"]
    output = {}
    for variant in variants:
        train_variant, test_variant = v1._augment(train, test, variant)
        epsilon, selection = _select_epsilon(
            train_variant, min_samples=configuration["min_samples"], seed=seed
        )
        model = DBSCAN(
            eps=epsilon, min_samples=configuration["min_samples"],
            metric="euclidean", algorithm="auto",
        ).fit(train_variant)
        predictions = v1._assign_to_training_cores(model, test_variant)
        active = variant != "ORIGINAL"
        added = train_variant[:, train.shape[1]:] if active else np.empty((len(train), 0))
        if active:
            active = bool(added.size and np.any(np.abs(added) > 1e-12))
        output[variant] = {
            "output": {
                "predictions": predictions,
                "epsilon": epsilon,
                "mechanism_active": active,
                "active_feature_count": int(np.sum(np.std(added, axis=0) > 1e-12)) if added.size else 0,
                "feature_delta_l1": float(np.mean(np.abs(added))) if added.size else 0.0,
                "training_cluster_count": len(set(model.labels_) - {-1}),
                "training_noise_count": int(np.sum(model.labels_ == -1)),
                "training_noise_fraction": float(np.mean(model.labels_ == -1)),
                "training_core_count": len(model.core_sample_indices_),
                "epsilon_selection": selection,
            },
            "mechanism_active": active,
            "mechanism_inactive_reason": (
                "unchanged DBSCAN reference" if variant == "ORIGINAL" else
                "fitted augmented coordinates were all zero"
            ) if not active else None,
        }
    return output


def _scorer(variant, output, evaluator):
    config = {
        "min_samples": v1.MIN_SAMPLES,
        "epsilon_candidates": list(SELECTION_QUANTILES),
        "epsilon_selection_objective": SELECTION_OBJECTIVE,
        "selection_data": "training features only; evaluator labels unavailable",
        "metric": "euclidean",
        "test_assignment": "nearest fitted core point within epsilon, otherwise abstain -1",
    }
    report = discovery_report(
        evaluator["test_labels"], output["predictions"], streaming=False,
        mechanism_active=bool(output["mechanism_active"]),
        mechanism_reason=("unchanged DBSCAN reference" if variant == "ORIGINAL" else
                          "fitted augmented coordinates were all zero"),
        config=config, baseline_config=config,
    )
    selected = output["epsilon_selection"]["selected_candidate"]
    return {
        **report,
        **report["discovery"],
        "prequential_status": report["prequential"]["status"],
        "prequential_reason": report["prequential"]["reason"],
        "epsilon": float(output["epsilon"]),
        "selected_epsilon_quantile": selected["quantile"],
        "selection_training_cluster_count": selected["training_cluster_count"],
        "selection_training_coverage": selected["training_coverage"],
        "selection_training_silhouette": selected["training_silhouette_nonnoise"],
        "selection_score": selected["selection_score"],
        "selection_fallback": bool(output["epsilon_selection"]["fallback_no_valid_partition"]),
        "epsilon_candidate_count": len(output["epsilon_selection"]["candidate_diagnostics"]),
        "training_cluster_count": int(output["training_cluster_count"]),
        "training_noise_count": int(output["training_noise_count"]),
        "training_noise_fraction": float(output["training_noise_fraction"]),
        "training_core_count": int(output["training_core_count"]),
        "active_feature_count": int(output["active_feature_count"]),
        "feature_delta_l1": float(output["feature_delta_l1"]),
    }


def _source_sha256() -> str:
    digest = hashlib.sha256()
    for path in (
        Path(__file__).resolve(),
        ROOT / "experiments/run_dbscan_realdata_v1.py",
        ROOT / "experiments/run_real_data_protocol_v3.py",
        ROOT / "src/lmoment_lifelong/benchmark_protocol.py",
        ROOT / "src/lmoment_lifelong/metrics.py",
        ROOT / "src/lmoment_lifelong/statistics.py",
    ):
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
    for dataset in v1.DATASETS:
        for seed in v1.SEEDS:
            train, test, test_labels, metadata = v1._dataset_split(dataset, seed)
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
                "method": v1.METHOD,
                "metric": "euclidean",
                "min_samples": v1.MIN_SAMPLES,
                "epsilon_candidates": list(SELECTION_QUANTILES),
                "epsilon_selection_objective": SELECTION_OBJECTIVE,
                "selection_scope": "training features only; no target labels or held-out features",
                "heldout_assignment": "nearest fitted core sample within epsilon; otherwise abstain",
                "variant_set": list(v1.VARIANTS),
                "train_samples": len(train),
                "test_samples": len(test),
            }
            record = run_adapter(
                experiment_id="dbscan_realdata_v2",
                algorithm_id=f"{dataset.upper()}:{v1.ALGORITHM_ID}",
                method=v1.METHOD,
                reference_implementation=v1.REFERENCE,
                applicability=v1._applicability(),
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
        "experiment_id": "dbscan_realdata_v2",
        "status": "two_dataset_three_seed_label_free_training_selection_exploratory_pilot",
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
        "seeds": list(v1.SEEDS),
        "variants": list(v1.VARIANTS),
        "methods": [{"algorithm_id": v1.ALGORITHM_ID, "method": v1.METHOD,
                     "reference": v1.REFERENCE}],
        "datasets": datasets,
        "interpretation_notes": [
            "This separately versioned follow-up responds to the q90 v1 one-cluster collapse; all v1 artifacts remain unchanged.",
            "For each variant and split, epsilon is selected on training features only by maximizing non-noise silhouette times training coverage over nine fixed k-distance quantiles; target labels are never available to selection.",
            "sklearn DBSCAN is unchanged. The held-out nearest-core assignment is an explicit extension: nearest training core within epsilon, else abstain -1.",
            "Held-out labels are evaluator-only. Coverage, full/covered mapped accuracy, ARI/NMI, training cluster diagnostics, and selection diagnostics are recorded.",
            "Static batch evaluation has prequential status not_applicable; no causal streaming claim is made.",
        ],
        "limitations": [
            "Only Wine and Optdigits with three split seeds; this is exploratory and not confirmatory.",
            "Training silhouette multiplied by coverage is one label-free tuning criterion and may prefer partitions that do not match semantic classes.",
            "The nearest-core prediction extension is not part of sklearn DBSCAN and may differ from other inductive extensions.",
            "The generic L-moment feature map is an augmentation, not a core replacement; the method remains Euclidean density connectivity.",
            "No variable-density benchmark, larger dataset, or external DBSCAN implementation comparison is included.",
        ],
        "prior_version": {
            "experiment_id": "dbscan_realdata_v1",
            "manifest": "docs/evidence/dbscan-real-v1/manifest.json",
            "status": "preserved_negative_result_all_training_fits_single_cluster",
        },
        "records": records,
        "started_unix": started,
    }
    result_path = ROOT / "results/dbscan_realdata_v2/protocol_runs.json"
    manifest_path = ROOT / "docs/evidence/dbscan-real-v2/manifest.json"
    if result_path.exists() or manifest_path.exists():
        raise FileExistsError("Versioned DBSCAN v2 evidence already exists")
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
        "seed_count": len(v1.SEEDS),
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
