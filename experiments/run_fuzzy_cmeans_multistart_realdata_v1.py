"""Run five-start fuzzy C-means with matched LM5/LM10 and ordinary-moment controls.

This is a CPU exploratory benchmark on the existing Wine/Optdigits splits.
The learner preserves fuzzy C-means' squared-error objective and alternating
membership/centroid updates. Moment variants augment the input geometry.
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

from lmoment_lifelong.benchmark_protocol import run_adapter
from lmoment_lifelong.fuzzy_cmeans import FuzzyCMeans
from lmoment_lifelong.metrics import discovery_report

ROOT = Path(__file__).resolve().parents[1]
METHOD = "FuzzyCMeans"
ALGORITHM_ID = "CL-14"
REFERENCE = "custom Bezdek-style fuzzy C-means alternating updates; five initializations selected by training objective"


def _applicability() -> dict:
    result = {}
    for variant in VARIANTS:
        if variant == "ORIGINAL":
            category, rationale = "reference", "unmodified fuzzy C-means squared-Euclidean objective"
        elif variant.startswith("LM"):
            category, rationale = "augment", "train-fitted L-moment weighted features; fuzzy objective and membership updates unchanged"
        elif variant.startswith("MOM"):
            category, rationale = "control", "train-fitted ordinary central-moment weighted features"
        else:
            category, rationale = "control", "unweighted standardized signed-power feature control"
        result[variant] = {"class": category, "rationale": rationale}
    return result


def _runner(data, seed, configuration, variants):
    del seed
    train, test = data["train_features"], data["test_features"]
    output = {}
    for variant in variants:
        train_variant, test_variant = _augment(train, test, variant)
        fit_started = time.perf_counter()
        candidates = [FuzzyCMeans(
            configuration["n_clusters"], fuzzifier=2.0, max_iter=300,
            tolerance=1e-5, random_state=int(configuration["split_seed"]) + init,
        ).fit(train_variant) for init in range(configuration["n_init"])]
        selected_init = min(range(len(candidates)), key=lambda init: candidates[init].objective_)
        model = candidates[selected_init]
        fit_seconds = time.perf_counter() - fit_started
        prediction_started = time.perf_counter()
        predictions = model.predict(test_variant)
        memberships = model.predict_proba(test_variant)
        prediction_seconds = time.perf_counter() - prediction_started
        output[variant] = {
            "output": {
                "predictions": predictions,
                "membership": memberships,
                "objective": model.objective_,
                "iterations": model.n_iter_,
                "converged": model.converged_,
                "fit_seconds": fit_seconds,
                "prediction_seconds": prediction_seconds,
                "n_init": len(candidates),
                "selected_init": selected_init,
            },
            "mechanism_active": variant != "ORIGINAL",
            "mechanism_inactive_reason": "unchanged fuzzy C-means reference implementation" if variant == "ORIGINAL" else None,
        }
    return output


def _scorer(variant, output, evaluator):
    predictions = np.asarray(output["predictions"], dtype=int)
    labels = np.asarray(evaluator["test_labels"], dtype=int)
    n_clusters = int(np.asarray(output["membership"]).shape[1])
    report = discovery_report(
        labels, predictions, streaming=False, mechanism_active=variant != "ORIGINAL",
        mechanism_reason="unchanged fuzzy C-means reference" if variant == "ORIGINAL" else None,
        config={"n_clusters": n_clusters, "fuzzifier": 2.0, "max_iter": 300,
                "n_init": int(output["n_init"])},
        baseline_config={"n_clusters": n_clusters, "fuzzifier": 2.0, "max_iter": 300,
                         "n_init": int(output["n_init"])},
    )
    membership = np.asarray(output["membership"], dtype=float)
    return {
        **report,
        **report["discovery"],
        "prequential_status": report["prequential"]["status"],
        "prequential_reason": report["prequential"]["reason"],
        "fuzzy_objective": float(output["objective"]),
        "iterations": int(output["iterations"]),
        "fit_seconds": float(output["fit_seconds"]),
        "prediction_seconds": float(output["prediction_seconds"]),
        "n_init": int(output["n_init"]),
        "selected_init": int(output["selected_init"]),
        "fuzzy_partition_coefficient": float(np.mean(np.sum(membership**2, axis=1))),
        "partition_entropy": float(-np.mean(np.sum(membership * np.log(np.maximum(membership, 1e-15)), axis=1))),
        "converged": bool(output["converged"]),
    }


def _source_sha256() -> str:
    paths = (
        Path(__file__).resolve(),
        ROOT / "experiments/run_real_data_protocol_v3.py",
        ROOT / "src/lmoment_lifelong/medoids.py",
        ROOT / "src/lmoment_lifelong/fuzzy_cmeans.py",
        ROOT / "src/lmoment_lifelong/metrics.py",
        ROOT / "src/lmoment_lifelong/benchmark_protocol.py",
        ROOT / "src/lmoment_lifelong/statistics.py",
    )
    digest = hashlib.sha256()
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
        ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    source_sha = _source_sha256()
    records = []
    datasets = {}
    for dataset in DATASETS:
        for seed in SEEDS:
            train, test, test_labels, metadata = _dataset_split(dataset, seed)
            datasets.setdefault(dataset, {
                "dataset_id": dataset,
                "dataset_source": DATASETS[dataset]["source"],
                "dataset_source_url": DATASETS[dataset]["source_url"],
                "dataset_docs": DATASETS[dataset]["dataset_docs"],
                "dataset_shape": metadata["dataset_shape"],
                "feature_sha256": metadata["feature_sha256"],
                "source_file_receipts": metadata["source_file_receipts"],
                "preprocessing": metadata["preprocessing"],
                "split": metadata["split"],
                "training_rows_used": metadata["training_rows_used"],
                "training_subset_policy": metadata["training_subset_policy"],
            })
            configuration = {
                "dataset": dataset,
                "split_seed": seed,
                "n_clusters": int(metadata["n_clusters"]),
                "distance": "Euclidean",
                "initialization": "random simplex memberships",
                "objective": "sum_ij u_ij^m * squared_euclidean(x_j, center_i)",
                "fuzzifier": 2.0,
                "max_iter": 300,
                "tolerance": 1e-5,
                "n_init": 5,
                "selection": "minimum training fuzzy objective; labels and held-out metrics excluded",
                "feature_adapter": "existing train-fitted order-weighted signed-power augmentation, clipped at 8 standard deviations",
                "variant_set": list(VARIANTS),
                "train_samples": len(train),
                "test_samples": len(test),
                "class_count_source": "predeclared dataset protocol; evaluator labels are not passed to fuzzy C-means",
            }
            record = run_adapter(
                experiment_id="fuzzy_cmeans_multistart_realdata_v1",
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
            record["family"] = "classical_fuzzy_partition_clustering"
            records.append(record)

    payload = {
        "schema": 1,
        "experiment_id": "fuzzy_cmeans_multistart_realdata_v1",
        "status": "two_dataset_three_seed_exploratory_pilot_not_confirmatory",
        "source_revision": source_revision,
        "adapter_source_sha256": source_sha,
        "python": sys.version,
        "platform": platform.platform(),
        "execution_resources": {"device": "CPU", "gpu_used": False,
                                 "logical_cpu_count": os.cpu_count(),
                                 "process_peak_rss_kib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss},
        "numpy": np.__version__,
        "scipy": importlib.metadata.version("scipy"),
        "scikit_learn": importlib.metadata.version("scikit-learn"),
        "seeds": list(SEEDS),
        "variants": list(VARIANTS),
        "methods": [{"algorithm_id": ALGORITHM_ID, "method": METHOD,
                     "reference": REFERENCE}],
        "datasets": datasets,
        "interpretation_notes": [
            "Five independent membership initializations use the same objective, and the minimum training fuzzy objective is selected without evaluator labels.",
            "Three split seeds define data splits; each split and feature variant uses five deterministic initialization seeds.",
            "LM5/LM10/MOM5/MOM10/NAIVE variants change only train-fitted feature geometry; they do not replace the fuzzy C-means objective.",
            "Known dataset class counts are predeclared protocol settings. Test labels are evaluator-only and never passed to the clustering adapter.",
            "Static clustering has prequential status not_applicable with an explicit reason; full mapped accuracy uses the evaluation-set Hungarian protocol.",
            "This is a custom implementation of the standard fuzzy C-means objective and alternating updates, not an original software reproduction.",
        ],
        "limitations": [
            "Only Wine and Optdigits are included, with three split seeds and no hyperparameter search or confirmatory inference.",
            "Five-start selection mitigates but does not eliminate local minima or characterize initialization sensitivity exhaustively.",
            "The feature augmentation is generic, not a canonical fuzzy C-means adaptation, and changes Euclidean geometry by design.",
            "No objective-aware L-moment core replacement is mathematically claimed; fuzzy memberships and weighted squared-error minimization remain intact.",
        ],
        "records": records,
    }
    result_path = ROOT / "results/fuzzy_cmeans_multistart_realdata_v1/protocol_runs.json"
    manifest_path = ROOT / "docs/evidence/fuzzy-cmeans-multistart-real-v1/manifest.json"
    if result_path.exists() or manifest_path.exists():
        raise FileExistsError("Versioned fuzzy C-means multi-start v1 evidence already exists")
    result_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    raw = json.dumps(payload, indent=2, sort_keys=True) + "\n"
    result_path.write_text(raw)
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
