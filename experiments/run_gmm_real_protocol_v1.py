"""Run a controlled GaussianMixture cross-family pilot on Wine and Optdigits."""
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
from sklearn.metrics import adjusted_rand_score
from sklearn.mixture import GaussianMixture

from lmoment_lifelong.benchmark_protocol import run_adapter

ROOT = Path(__file__).resolve().parents[1]
BASE = runpy.run_path(str(ROOT / "experiments/run_real_data_protocol_v2.py"))
SEEDS = BASE["SEEDS"]
VARIANTS = BASE["VARIANTS"]


def _runner(data, seed, config, variants):
    train, test = data["train_features"], data["test_features"]
    output = {}
    for variant in variants:
        fitted_train, fitted_test = BASE["_augment"](train, test, variant)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            model = GaussianMixture(
                n_components=config["n_components"],
                covariance_type="full",
                n_init=config["n_init"],
                max_iter=config["max_iter"],
                tol=config["tol"],
                reg_covar=config["reg_covar"],
                random_state=seed,
            ).fit(fitted_train)
        output[variant] = {
            "output": {
                "predictions": model.predict(fitted_test),
                "converged": bool(model.converged_),
                "iterations": int(model.n_iter_),
                "lower_bound": float(model.lower_bound_),
                "warning_messages": [str(item.message) for item in caught],
            },
            "mechanism_active": variant != "ORIGINAL",
            "mechanism_inactive_reason": "unchanged Gaussian mixture reference" if variant == "ORIGINAL" else None,
        }
    return output


def _scorer(variant, output, evaluator):
    del variant
    return {
        "heldout_ari": float(adjusted_rand_score(evaluator["test_labels"], output["predictions"])),
        "coverage": 1.0,
        "converged": output["converged"],
        "iterations": output["iterations"],
        "lower_bound": output["lower_bound"],
        "warning_count": len(output["warning_messages"]),
    }


def _source_sha256() -> str:
    digest = hashlib.sha256()
    for path in (
        Path(__file__).resolve(),
        ROOT / "experiments/run_real_data_protocol_v2.py",
        ROOT / "src/lmoment_lifelong/benchmark_protocol.py",
        ROOT / "src/lmoment_lifelong/statistics.py",
    ):
        digest.update(str(path.relative_to(ROOT)).encode())
        digest.update(b"\0")
        digest.update(path.read_bytes())
    return digest.hexdigest()


def main():
    started = time.time()
    source_revision = subprocess.check_output(
        ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True
    ).strip()
    source_sha = _source_sha256()
    records = []
    dataset_specs = {}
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
            learner_metadata = {
                key: value for key, value in metadata.items()
                if key != "source_file_receipts"
            }
            config = {
                "dataset": dataset,
                **learner_metadata,
                "n_components": int(spec["class_count"]),
                "covariance_type": "full",
                "n_init": 3,
                "max_iter": 300,
                "tol": 1e-3,
                "reg_covar": 1e-4,
                "moment_feature_scaling": "per-order weighted power pooled across features; training-standard-deviation scaled and clipped at 8",
            }
            record = run_adapter(
                experiment_id="gaussian_mixture_real_data_protocol_v1",
                algorithm_id=f"{dataset.upper()}:CL-03",
                method="GaussianMixture",
                reference_implementation="sklearn.mixture.GaussianMixture",
                applicability=BASE["_applicability"]("GaussianMixture"),
                runner=_runner,
                scorer=_scorer,
                data={"train_features": train, "test_features": test},
                evaluator_data={"test_labels": test_y},
                seed=seed,
                configuration=config,
                source_revision=source_revision,
                adapter_source_sha256=source_sha,
            )
            record["dataset_id"] = dataset
            record["family"] = "classical_clustering"
            records.append(record)

    payload = {
        "schema": 1,
        "experiment_id": "gaussian_mixture_real_data_protocol_v1",
        "status": "real_data_exploratory_pilot_not_confirmatory",
        "source_revision": source_revision,
        "adapter_source_sha256": source_sha,
        "python": sys.version,
        "platform": platform.platform(),
        "execution_resources": {
            "device": "CPU", "gpu_used": False, "logical_cpu_count": os.cpu_count(),
        },
        "numpy": np.__version__,
        "scipy": importlib.metadata.version("scipy"),
        "scikit_learn": importlib.metadata.version("scikit-learn"),
        "seeds": list(SEEDS),
        "variants": list(VARIANTS),
        "methods": [{
            "algorithm_id": "CL-03", "method": "GaussianMixture",
            "reference": "sklearn.mixture.GaussianMixture",
        }],
        "datasets": dataset_specs,
        "interpretation_notes": [
            "GaussianMixture is the named scikit-learn full-covariance reference; class count is a predeclared task parameter and labels are evaluator-only.",
            "LM and control variants use the same pooled train-fitted higher-order feature adapter as real-data protocol v2.",
            "Held-out ARI is external evaluation only; it is not used for fitting, component selection, or configuration choice.",
            "Convergence flags, lower bounds, and warnings are retained for each variant.",
        ],
        "limitations": [
            "Only Wine and Optdigits are covered, with three seeds per dataset.",
            "No hyperparameter search, strong published baseline reproduction, or confirmatory inference.",
            "Anomaly and clustering labels are task evaluation labels, not learner inputs.",
        ],
        "records": records,
    }
    result_path = ROOT / "results/gmm_real_v1/protocol_runs.json"
    manifest_path = ROOT / "docs/evidence/gmm-real-v1/manifest.json"
    if result_path.exists() or manifest_path.exists():
        raise FileExistsError("Versioned GaussianMixture pilot artifacts already exist")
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
        "dataset_count": len(dataset_specs),
        "method_count": 1,
        "seed_count": len(SEEDS),
        "logical_run_count": sum(len(row["observations"]) for row in records),
        "variant_observation_count": sum(len(row["observations"]) for row in records),
        "not_applicable_count": sum(
            observation["status"] == "not_applicable"
            for row in records for observation in row["observations"]
        ),
        "started_unix": started,
    }
    manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
