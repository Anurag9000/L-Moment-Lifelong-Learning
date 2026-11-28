"""Run Fuzzy C-means++ with matched LM5/LM10 and ordinary-moment controls.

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
from lmoment_lifelong.fuzzy_cmeans import FuzzyCMeansPlusPlus
from lmoment_lifelong.metrics import discovery_report

ROOT = Path(__file__).resolve().parents[1]
METHOD = "FuzzyCMeansPlusPlus"
ALGORITHM_ID = "CL-15"
REFERENCE = "Fuzzy C-means++ K-means++ center seeding with standard FCM membership and weighted-centroid updates; Stetco, Zeng, and Keane (2015), doi:10.1016/j.eswa.2015.05.014"


def _applicability() -> dict:
    result = {}
    for variant in VARIANTS:
        if variant == "ORIGINAL":
            category, rationale = "reference", "fuzzy C-means++ K-means++ seeding and standard fuzzy squared-error objective"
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
        model = FuzzyCMeansPlusPlus(
            configuration["n_clusters"], fuzzifier=2.0, max_iter=300,
            tolerance=1e-5, random_state=int(configuration["split_seed"]),
        ).fit(train_variant)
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
                "initial_center_indices": model.initial_center_indices_,
                "fit_seconds": fit_seconds,
                "prediction_seconds": prediction_seconds,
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
        config={"n_clusters": n_clusters, "fuzzifier": 2.0, "max_iter": 300, "initialization": "K-means++"},
        baseline_config={"n_clusters": n_clusters, "fuzzifier": 2.0, "max_iter": 300, "initialization": "K-means++"},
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
                "initialization": "K-means++ sampled observations; initialize standard FCM memberships from center distances",
                "objective": "sum_ij u_ij^m * squared_euclidean(x_j, center_i)",
                "fuzzifier": 2.0,
                "max_iter": 300,
                "tolerance": 1e-5,
                "feature_adapter": "existing train-fitted order-weighted signed-power augmentation, clipped at 8 standard deviations",
                "variant_set": list(VARIANTS),
                "train_samples": len(train),
                "test_samples": len(test),
                "class_count_source": "predeclared dataset protocol; evaluator labels are not passed to fuzzy C-means",
            }
            record = run_adapter(
                experiment_id="fuzzy_cmeans_pp_realdata_v1",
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
        "experiment_id": "fuzzy_cmeans_pp_realdata_v1",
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
            "Fuzzy C-means++ uses K-means++ seeding, then the standard fuzzy C-means membership and weighted-centroid updates.",
            "Three split seeds define data splits and seed the K-means++ center selection deterministically.",
            "LM5/LM10/MOM5/MOM10/NAIVE variants change only train-fitted feature geometry; they do not replace the fuzzy C-means objective.",
            "Known dataset class counts are predeclared protocol settings. Test labels are evaluator-only and never passed to the clustering adapter.",
            "Static clustering has prequential status not_applicable with an explicit reason; full mapped accuracy uses the evaluation-set Hungarian protocol.",
            "This custom implementation follows the Fuzzy C-means++ seeding idea from Stetco et al. (2015) and Bezdek-style updates; it is not their original software reproduction.",
        ],
        "limitations": [
            "Only Wine and Optdigits are included, with three split seeds and no hyperparameter search or confirmatory inference.",
            "One K-means++ initialization per split; no multi-start search or cluster-count tuning.",
            "The feature augmentation is generic, not a canonical FCM++ adaptation, and changes Euclidean geometry by design.",
            "L-moments change input geometry; they do not replace the FCM++ initialization or fuzzy objective.",
        ],
        "records": records,
    }
    result_path = ROOT / "results/fuzzy_cmeans_pp_realdata_v1/protocol_runs.json"
    manifest_path = ROOT / "docs/evidence/fuzzy-cmeans-pp-real-v1/manifest.json"
    if result_path.exists() or manifest_path.exists():
        raise FileExistsError("Versioned Fuzzy C-means++ v1 evidence already exists")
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
