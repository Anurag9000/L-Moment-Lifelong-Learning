"""Run PAM k-medoids with matched LM5/LM10 and moment-control variants.

This is a CPU exploratory benchmark on the existing Wine/Optdigits splits. The
reference algorithm is classical Partitioning Around Medoids (BUILD + SWAP),
not a K-means proxy. Moment variants augment the input geometry; no unsupported
claim is made that moments replace PAM's medoid objective.
"""
from __future__ import annotations

import hashlib
import importlib.metadata
import json
import os
import platform
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
from run_real_data_protocol_v3 import DATASETS, SEEDS, VARIANTS, _augment, _dataset_split
from sklearn.metrics import adjusted_rand_score

from lmoment_lifelong.benchmark_protocol import run_adapter
from lmoment_lifelong.medoids import PAM

ROOT = Path(__file__).resolve().parents[1]
METHOD = "KMedoids_PAM"
ALGORITHM_ID = "CL-11"
REFERENCE = "custom PAM BUILD + exhaustive SWAP, based on Kaufman and Rousseeuw (1990), ch. 2"


def _applicability() -> dict:
    result = {}
    for variant in VARIANTS:
        if variant == "ORIGINAL":
            category, rationale = "reference", "unmodified Euclidean PAM medoid objective"
        elif variant.startswith("LM"):
            category, rationale = "augment", "train-fitted L-moment weighted features; PAM objective unchanged"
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
        model = PAM(configuration["n_clusters"]).fit(train_variant)
        output[variant] = {
            "output": {
                "predictions": model.predict(test_variant),
                "medoid_indices": model.medoid_indices_,
                "objective": model.inertia_,
                "swap_count": model.n_swaps_,
                "converged": model.converged_,
            },
            "mechanism_active": variant != "ORIGINAL",
            "mechanism_inactive_reason": "unchanged PAM reference implementation" if variant == "ORIGINAL" else None,
        }
    return output


def _scorer(variant, output, evaluator):
    del variant
    predictions = np.asarray(output["predictions"], dtype=int)
    labels = np.asarray(evaluator["test_labels"], dtype=int)
    return {
        "heldout_ari": float(adjusted_rand_score(labels, predictions)),
        "coverage": float(np.mean(predictions >= 0)),
        "medoid_objective": float(output["objective"]),
        "swap_count": int(output["swap_count"]),
        "converged": bool(output["converged"]),
    }


def _source_sha256() -> str:
    paths = (
        Path(__file__).resolve(),
        ROOT / "experiments/run_real_data_protocol_v3.py",
        ROOT / "src/lmoment_lifelong/medoids.py",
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
    result_path = ROOT / "results/kmedoids_pam_realdata_v1/protocol_runs.json"
    manifest_path = ROOT / "docs/evidence/kmedoids-pam-real-v1/manifest.json"
    if result_path.exists() or manifest_path.exists():
        raise FileExistsError("The v1 attempt is immutable; use the v2 runner for a new attempt")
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
                "initialization": "PAM BUILD greedy medoid selection",
                "refinement": "exhaustive one-medoid/one-nonmedoid SWAP until no improving swap",
                "feature_adapter": "existing train-fitted order-weighted signed-power augmentation, clipped at 8 standard deviations",
                "variant_set": list(VARIANTS),
                "train_samples": len(train),
                "test_samples": len(test),
                "class_count_source": "predeclared dataset protocol; evaluator labels are not passed to PAM",
            }
            record = run_adapter(
                experiment_id="kmedoids_pam_realdata_v1",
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
            record["family"] = "classical_medoid_clustering"
            records.append(record)

    payload = {
        "schema": 1,
        "experiment_id": "kmedoids_pam_realdata_v1",
        "status": "two_dataset_three_seed_exploratory_pilot_not_confirmatory",
        "source_revision": source_revision,
        "adapter_source_sha256": source_sha,
        "python": sys.version,
        "platform": platform.platform(),
        "execution_resources": {"device": "CPU", "gpu_used": False,
                                 "logical_cpu_count": os.cpu_count()},
        "numpy": np.__version__,
        "scipy": importlib.metadata.version("scipy"),
        "scikit_learn": importlib.metadata.version("scikit-learn"),
        "seeds": list(SEEDS),
        "variants": list(VARIANTS),
        "methods": [{"algorithm_id": ALGORITHM_ID, "method": METHOD,
                     "reference": REFERENCE}],
        "datasets": datasets,
        "interpretation_notes": [
            "PAM uses the Euclidean sum-of-dissimilarities medoid objective with BUILD initialization and exhaustive improving SWAPs.",
            "The method is deterministic given the split; the three seed IDs vary data splits and do not represent stochastic PAM restarts.",
            "LM5/LM10/MOM5/MOM10/NAIVE variants change only train-fitted feature geometry; they do not replace the PAM objective.",
            "Known dataset class counts are predeclared protocol settings. Test labels are evaluator-only and never passed to the clustering adapter.",
            "This is an exploratory adapter implementation based on the published PAM procedure, not a reproduction of the authors' original software.",
        ],
        "limitations": [
            "Only Wine and Optdigits are included, with three split seeds and no hyperparameter search or confirmatory inference.",
            "PAM stores a full pairwise distance matrix and is intended for small/medium samples; no large-scale medoid variant is tested.",
            "The feature augmentation is generic, not a canonical PAM adaptation, and changes Euclidean geometry by design.",
            "No objective-aware L-moment core replacement is mathematically claimed; medoids and original dissimilarity minimization remain intact.",
        ],
        "records": records,
    }
    result_path = ROOT / "results/kmedoids_pam_realdata_v1/protocol_runs.json"
    manifest_path = ROOT / "docs/evidence/kmedoids-pam-real-v1/manifest.json"
    if result_path.exists() or manifest_path.exists():
        raise FileExistsError("Versioned PAM evidence already exists")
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
