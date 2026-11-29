"""Run Ward agglomerative clustering with LM5/LM10 and controls.

Agglomerative clustering has no inductive ``predict`` operation. This pilot
therefore uses the standard transductive batch protocol: the estimator clusters
the complete unlabeled evaluation sample, and labels are passed only to the
scorer after assignments are fixed. It does not invent a held-out prediction
extension or claim prequential performance.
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
from sklearn.cluster import AgglomerativeClustering
from sklearn.datasets import load_wine
from sklearn.preprocessing import StandardScaler

from run_real_data_protocol_v3 import (
    DATASETS, SEEDS, VARIANTS, _augment, _download_optdigits, _sample_training_rows,
)
from lmoment_lifelong.benchmark_protocol import content_hash, run_adapter
from lmoment_lifelong.metrics import discovery_report

ROOT = Path(__file__).resolve().parents[1]
METHOD = "AgglomerativeClustering_Ward"
ALGORITHM_ID = "CL-04"
REFERENCE = (
    "sklearn.cluster.AgglomerativeClustering(linkage='ward', metric='euclidean'); "
    "Ward (1963), doi:10.1080/01621459.1963.10500845"
)
SAMPLE_LIMIT = 800


def _dataset_sample(dataset: str, seed: int):
    spec = DATASETS[dataset]
    if dataset == "wine":
        bunch = load_wine()
        full_x = np.asarray(bunch.data, dtype=np.float64)
        full_y = np.asarray(bunch.target, dtype=np.int64)
        rng = np.random.default_rng(seed)
        indices = np.sort(rng.choice(len(full_x), size=int(0.7 * len(full_x)), replace=False))
        x, y = full_x[indices], full_y[indices]
        receipt = {}
        sampling = "70 percent target-independent seeded row sample from all observations"
        source_shape = list(full_x.shape)
        feature_sha = content_hash(full_x)
        index_sha = content_hash(indices)
    elif dataset == "digits":
        train_rows, test_rows, receipt = _download_optdigits(
            Path.home() / ".cache/lmoment_lifelong_learning/datasets/optdigits"
        )
        selected_rows, indices = _sample_training_rows(train_rows, seed, SAMPLE_LIMIT)
        x = selected_rows[:, :64].astype(np.float64)
        y = selected_rows[:, 64].astype(np.int64)
        full_x = np.vstack((train_rows[:, :64], test_rows[:, :64])).astype(np.float64)
        sampling = f"{SAMPLE_LIMIT} seeded target-independent rows from official UCI training partition"
        source_shape = list(full_x.shape)
        feature_sha = content_hash(full_x)
        index_sha = content_hash(indices)
    else:
        raise ValueError(dataset)
    x = StandardScaler().fit_transform(x)
    metadata = {
        "dataset_id": dataset,
        "dataset_source": spec["source"],
        "dataset_source_url": spec["source_url"],
        "dataset_docs": spec["dataset_docs"],
        "dataset_shape": source_shape,
        "feature_sha256": feature_sha,
        "source_file_receipts": receipt,
        "preprocessing": "StandardScaler fitted on the complete unlabeled clustering sample",
        "sampling_policy": sampling,
        "sample_indices_sha256": index_sha,
        "cluster_sample_count": len(x),
        "n_clusters": int(spec["class_count"]),
        "label_access": "labels carried only to evaluator after target-independent row selection",
    }
    return x, y, metadata


def _applicability() -> dict:
    result = {}
    for variant in VARIANTS:
        if variant == "ORIGINAL":
            cls, rationale = "reference", "unmodified Euclidean Ward minimum-variance hierarchy"
        elif variant.startswith("LM"):
            cls, rationale = "augment", "train-fitted L-moment weighted features; Ward linkage and cut unchanged"
        elif variant.startswith("MOM"):
            cls, rationale = "control", "train-fitted ordinary central-moment weighted features"
        else:
            cls, rationale = "control", "unweighted standardized signed-power feature control"
        result[variant] = {"class": cls, "rationale": rationale}
    return result


def _runner(data, seed, configuration, variants):
    del seed
    features = data["cluster_features"]
    output = {}
    for variant in variants:
        transformed, _ = _augment(features, features, variant)
        mechanism_active = variant != "ORIGINAL"
        if mechanism_active:
            added = transformed[:, features.shape[1]:]
            mechanism_active = bool(added.size and np.any(np.abs(added) > 1e-12))
            active_count = int(np.sum(np.std(added, axis=0) > 1e-12)) if added.size else 0
            feature_delta_l1 = float(np.mean(np.abs(added))) if added.size else 0.0
        else:
            active_count = 0
            feature_delta_l1 = 0.0
        started = time.perf_counter()
        estimator = AgglomerativeClustering(
            n_clusters=configuration["n_clusters"],
            linkage="ward",
            metric="euclidean",
            compute_full_tree=True,
            compute_distances=False,
        ).fit(transformed)
        output[variant] = {
            "output": {
                "predictions": estimator.labels_.astype(np.int64),
                "fit_seconds": float(time.perf_counter() - started),
                "training_cluster_count": int(len(np.unique(estimator.labels_))),
                "active_feature_count": active_count,
                "feature_delta_l1": feature_delta_l1,
                "mechanism_active": mechanism_active,
            },
            "mechanism_active": mechanism_active,
            "mechanism_inactive_reason": (
                "unchanged Ward reference" if variant == "ORIGINAL" else
                "fitted augmented coordinates were all zero"
            ) if not mechanism_active else None,
        }
    return output


def _scorer(variant, output, evaluator):
    config = {
        "n_clusters": evaluator["n_clusters"],
        "linkage": "ward",
        "metric": "euclidean",
        "compute_full_tree": True,
        "fit_scope": "complete unlabeled evaluation sample; transductive batch clustering",
    }
    report = discovery_report(
        evaluator["labels"], output["predictions"], streaming=False,
        mechanism_active=bool(output["mechanism_active"]),
        mechanism_reason=("unchanged Ward reference" if variant == "ORIGINAL" else
                          "fitted augmented coordinates were all zero"),
        config=config, baseline_config=config,
    )
    return {
        **report,
        **report["discovery"],
        "prequential_status": report["prequential"]["status"],
        "prequential_reason": report["prequential"]["reason"],
        "fit_seconds": float(output["fit_seconds"]),
        "training_cluster_count": int(output["training_cluster_count"]),
        "active_feature_count": int(output["active_feature_count"]),
        "feature_delta_l1": float(output["feature_delta_l1"]),
    }


def _source_sha256() -> str:
    digest = hashlib.sha256()
    for path in (
        Path(__file__).resolve(),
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
    revision = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    source_sha = _source_sha256()
    records, datasets = [], {}
    for dataset in DATASETS:
        for seed in SEEDS:
            features, labels, metadata = _dataset_sample(dataset, seed)
            datasets.setdefault(dataset, metadata)
            configuration = {
                "dataset": dataset,
                "seed": seed,
                "n_clusters": metadata["n_clusters"],
                "linkage": "ward",
                "metric": "euclidean",
                "fit_scope": "complete unlabeled clustering sample; evaluator-only labels",
                "feature_adapter": "existing train-fitted L-moment/ordinary-moment signed-power augmentation, clipped at eight scaled units",
                "sample_count": len(features),
                "variant_set": list(VARIANTS),
            }
            record = run_adapter(
                experiment_id="agglomerative_realdata_v1",
                algorithm_id=f"{dataset.upper()}:{ALGORITHM_ID}",
                method=METHOD,
                reference_implementation=REFERENCE,
                applicability=_applicability(),
                runner=_runner,
                scorer=_scorer,
                data={"cluster_features": features},
                evaluator_data={"labels": labels, "n_clusters": metadata["n_clusters"]},
                seed=seed,
                configuration=configuration,
                source_revision=revision,
                adapter_source_sha256=source_sha,
            )
            record["dataset_id"] = dataset
            record["family"] = "hierarchical_clustering"
            records.append(record)

    payload = {
        "schema": 1,
        "experiment_id": "agglomerative_realdata_v1",
        "status": "two_dataset_three_seed_transductive_exploratory_pilot_not_confirmatory",
        "source_revision": revision,
        "adapter_source_sha256": source_sha,
        "python": sys.version,
        "platform": platform.platform(),
        "execution_resources": {
            "device": "CPU", "gpu_used": False,
            "logical_cpu_count": os.cpu_count(),
            "process_peak_rss_kib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        },
        "numpy": np.__version__,
        "scikit_learn": importlib.metadata.version("scikit-learn"),
        "seeds": list(SEEDS),
        "variants": list(VARIANTS),
        "methods": [{"algorithm_id": ALGORITHM_ID, "method": METHOD,
                     "reference": REFERENCE}],
        "datasets": datasets,
        "interpretation_notes": [
            "Reference is sklearn Ward agglomerative clustering with Euclidean metric and a predeclared cut at the dataset class count; the original feature matrix and target labels are separated between learner and evaluator.",
            "AgglomerativeClustering has no out-of-sample predict API. This is transductive batch clustering on each complete unlabeled clustering sample; predictions are scored on those same rows after fitting.",
            "Wine samples are selected by a seeded random row permutation without targets; Optdigits uses a seeded target-independent subset of the official training partition.",
            "Static batch evaluation has prequential status not_applicable. Coverage, full/covered mapped accuracy, ARI/NMI, activation, configuration comparability, and fit time are reported.",
            "LM5/LM10/MOM5/MOM10/NAIVE alter only the declared input geometry; Ward linkage and Euclidean variance-minimization remain unchanged.",
        ],
        "limitations": [
            "Only Wine and Optdigits with three seeded samples; exploratory, not confirmatory.",
            "The number of clusters is supplied from the dataset protocol, so unknown-K discovery is not tested.",
            "Hungarian mapped accuracy is post-hoc on the same unlabeled batch used for clustering and is optimistic; ARI/NMI are also in-sample clustering metrics.",
            "The generic moment feature map is an augmentation, not a canonical Ward-core replacement.",
            "No large-scale memory/time comparison, alternative linkage criterion, or hierarchical stability analysis is included.",
        ],
        "records": records,
        "started_unix": started,
    }
    result_path = ROOT / "results/agglomerative_realdata_v1/protocol_runs.json"
    manifest_path = ROOT / "docs/evidence/agglomerative-real-v1/manifest.json"
    if result_path.exists() or manifest_path.exists():
        raise FileExistsError("Versioned agglomerative v1 evidence already exists")
    result_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    result_path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    manifest = {
        "experiment_id": payload["experiment_id"],
        "status": payload["status"],
        "source_revision": revision,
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
            item["status"] == "not_applicable"
            for record in records for item in record["observations"]
        ),
        "started_unix": started,
    }
    manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
