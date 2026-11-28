"""Re-score four faithful clustering references with complete discovery metrics.

This v1 reporting campaign runs independently of earlier frozen result sets.
Held-out targets stay in the evaluator and Hungarian mapping is reported as a
post-hoc evaluation metric, never used for fitting or selection.
"""
from __future__ import annotations

import hashlib
import importlib.metadata
import json
import os
import platform
import runpy
import subprocess
import sys
import time
import warnings
from pathlib import Path

import numpy as np
from sklearn.mixture import GaussianMixture

from lmoment_lifelong.benchmark_protocol import run_adapter
from lmoment_lifelong.metrics import cluster_scores

ROOT = Path(__file__).resolve().parents[1]
BASE = runpy.run_path(str(ROOT / "experiments/run_real_data_protocol_v3.py"))
SEEDS = BASE["SEEDS"]
VARIANTS = BASE["VARIANTS"]
METHODS = (
    ("CL-01", "KMeans", "sklearn.cluster.KMeans"),
    ("CL-02", "MiniBatchKMeans", "sklearn.cluster.MiniBatchKMeans"),
    ("CL-03", "GaussianMixture", "sklearn.mixture.GaussianMixture"),
    ("CL-08", "Birch", "sklearn.cluster.Birch"),
)


def _applicability(method: str) -> dict:
    if method == "GaussianMixture":
        return BASE["_applicability"](method)
    return BASE["_applicability"](method)


def _runner(data, seed, config, variants):
    train, test = data["train_features"], data["test_features"]
    out = {}
    for variant in variants:
        fitted_train, fitted_test = BASE["_augment"](train, test, variant)
        if config["method"] == "GaussianMixture":
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                model = GaussianMixture(
                    n_components=config["n_clusters"], covariance_type="full",
                    n_init=3, max_iter=300, tol=1e-3, reg_covar=1e-4,
                    random_state=seed,
                ).fit(fitted_train)
            prediction = model.predict(fitted_test)
            details = {
                "converged": bool(model.converged_),
                "iterations": int(model.n_iter_),
                "lower_bound": float(model.lower_bound_),
                "warning_count": len(caught),
            }
        else:
            result = BASE["_fit_method"](
                config["method"], fitted_train, fitted_test,
                {"n_clusters": config["n_clusters"]}, seed,
            )
            prediction = result["predictions"]
            details = {key: value for key, value in result.items()
                       if key != "predictions"}
        out[variant] = {
            "output": {"predictions": np.asarray(prediction, dtype=np.int64), **details},
            "mechanism_active": variant != "ORIGINAL",
            "mechanism_inactive_reason": "unchanged named clustering reference" if variant == "ORIGINAL" else None,
        }
    return out


def _scorer_for():
    def score(variant, output, evaluator):
        metrics = cluster_scores(evaluator["test_labels"], output["predictions"])
        metrics.update({
            "prequential_status": "not_applicable",
            "prequential_reason": "static batch clustering has no causal stream predictions",
            "mechanism_active": variant != "ORIGINAL",
            "mechanism_inactive_reason": ("unchanged named clustering reference"
                                          if variant == "ORIGINAL" else None),
            "configuration_comparable": True,
            "configuration_differences": [],
            "comparison_eligible": True,
        })
        metrics.update({key: value for key, value in output.items()
                        if key != "predictions"})
        return metrics
    return score


def _source_sha256() -> str:
    digest = hashlib.sha256()
    for path in (
        Path(__file__).resolve(),
        ROOT / "experiments/run_real_data_protocol_v3.py",
        ROOT / "experiments/run_gmm_real_protocol_v1.py",
        ROOT / "src/lmoment_lifelong/benchmark_protocol.py",
        ROOT / "src/lmoment_lifelong/metrics.py",
        ROOT / "src/lmoment_lifelong/statistics.py",
    ):
        digest.update(str(path.relative_to(ROOT)).encode())
        digest.update(b"\0")
        digest.update(path.read_bytes())
    return digest.hexdigest()


def main():
    started = time.time()
    source_revision = subprocess.check_output(
        ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True,
    ).strip()
    source_sha = _source_sha256()
    records, dataset_specs = [], {}
    for dataset, spec in BASE["DATASETS"].items():
        for seed in SEEDS:
            train, test, test_y, metadata = BASE["_dataset_split"](dataset, seed)
            if dataset not in dataset_specs:
                dataset_specs[dataset] = {
                    key: metadata[key]
                    for key in (
                        "dataset_id", "dataset_source", "dataset_source_url", "dataset_docs",
                        "dataset_shape", "feature_sha256", "source_file_receipts",
                        "preprocessing", "split", "source_train_count", "training_rows_used",
                        "training_subset_policy",
                    )
                }
            learner_metadata = {key: value for key, value in metadata.items()
                                if key != "source_file_receipts"}
            data = {"train_features": train, "test_features": test}
            for algorithm_id, method, reference in METHODS:
                config = {
                    "dataset": dataset, "method": method, **learner_metadata,
                    "n_clusters": int(spec["class_count"]),
                    "moment_feature_scaling": "per-order train-fitted weights; train-scaled and clipped at 8",
                    "prequential_status": "not_applicable_static_batch_protocol",
                }
                if method == "KMeans":
                    config.update({"n_init": 10})
                elif method == "MiniBatchKMeans":
                    config.update({"n_init": 10, "batch_size": 128, "max_iter": 300,
                                   "reassignment_ratio": 0.01})
                elif method == "Birch":
                    config.update({"threshold": 0.5, "branching_factor": 50})
                else:
                    config.update({"covariance_type": "full", "n_init": 3,
                                   "max_iter": 300, "tol": 1e-3, "reg_covar": 1e-4})
                record = run_adapter(
                    experiment_id="clustering_discovery_reporting_v1",
                    algorithm_id=f"{dataset.upper()}:{algorithm_id}", method=method,
                    reference_implementation=reference,
                    applicability=_applicability(method), runner=_runner,
                    scorer=_scorer_for(), data=data,
                    evaluator_data={"test_labels": test_y}, seed=seed,
                    configuration=config, source_revision=source_revision,
                    adapter_source_sha256=source_sha,
                )
                record["dataset_id"] = dataset
                record["family"] = "classical_clustering"
                records.append(record)

    payload = {
        "schema": 1,
        "experiment_id": "clustering_discovery_reporting_v1",
        "status": "real_data_discovery_reporting_pilot_not_confirmatory",
        "source_revision": source_revision,
        "adapter_source_sha256": source_sha,
        "python": sys.version,
        "platform": platform.platform(),
        "execution_resources": {"device": "CPU", "gpu_used": False,
                                 "logical_cpu_count": os.cpu_count()},
        "numpy": np.__version__,
        "scipy": importlib.metadata.version("scipy"),
        "scikit_learn": importlib.metadata.version("scikit-learn"),
        "seeds": list(SEEDS), "variants": list(VARIANTS),
        "methods": [{"algorithm_id": i, "method": m, "reference": r}
                    for i, m, r in METHODS],
        "datasets": dataset_specs,
        "interpretation_notes": [
            "This is a fresh 144-observation run; earlier v1/v2/v3 and GaussianMixture records remain unchanged.",
            "Held-out labels enter only the evaluator. Full mapped accuracy uses evaluation-set Hungarian assignment and is a post-hoc score, not a learner signal or validation-fixed mapping.",
            "All methods are static/batch clustering; prequential performance is explicitly not applicable, not missing.",
            "Coverage and full mapped accuracy are mandatory and use the full held-out denominator; ARI/NMI supplement them.",
            "Known class count is fixed from the declared dataset task. No test metric is used for selection or tuning.",
        ],
        "limitations": [
            "Only Wine and Optdigits and three seeds are used; no confirmatory inference.",
            "Evaluation-set Hungarian mapping is optimistic and not directly interchangeable with a causal prequential mapping.",
            "Interventions are pooled train-fitted higher-order feature additions, not canonical published method adaptations.",
            "Held-out split and task class count are known by protocol; this is not open-world class discovery.",
        ],
        "records": records,
    }
    result_path = ROOT / "results/clustering_discovery_reporting_v1/protocol_runs.json"
    manifest_path = ROOT / "docs/evidence/clustering-discovery-reporting-v1/manifest.json"
    if result_path.exists() or manifest_path.exists():
        raise FileExistsError("Versioned clustering reporting artifacts already exist")
    result_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    result_path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    manifest = {
        "experiment_id": payload["experiment_id"], "status": payload["status"],
        "source_revision": source_revision, "adapter_source_sha256": source_sha,
        "result_path": str(result_path.relative_to(ROOT)),
        "result_bytes": result_path.stat().st_size,
        "result_sha256": hashlib.sha256(result_path.read_bytes()).hexdigest(),
        "dataset_count": len(dataset_specs), "method_count": len(METHODS),
        "seed_count": len(SEEDS),
        "logical_run_count": sum(len(r["observations"]) for r in records),
        "variant_observation_count": sum(len(r["observations"]) for r in records),
        "not_applicable_count": sum(o["status"] == "not_applicable"
                                     for r in records for o in r["observations"]),
        "started_unix": started,
    }
    manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
