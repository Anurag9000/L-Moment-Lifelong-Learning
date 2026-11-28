"""Execute a real adapter through the shared LM benchmark result protocol.

This is a small synthetic KMeans adapter smoke/pilot, not external-domain
validation. Learner inputs and evaluator labels are passed through separate
arguments to the adapter protocol.
"""
from __future__ import annotations

import hashlib
import json
import subprocess
from pathlib import Path

import numpy as np
from sklearn.cluster import KMeans
from sklearn.datasets import make_blobs
from sklearn.metrics import adjusted_rand_score
from sklearn.model_selection import train_test_split

from lmoment_lifelong.benchmark_protocol import run_adapter
from lmoment_lifelong.statistics import lmoments

ROOT = Path(__file__).resolve().parents[1]
VARIANTS = ("ORIGINAL", "LM5", "LM10", "MOM5", "MOM10", "NAIVE")
APPLICABILITY = {
    "ORIGINAL": {"class": "reference", "rationale": "unmodified sklearn KMeans"},
    "LM5": {"class": "augment", "rationale": "train-fitted order-five L-moment power features"},
    "LM10": {"class": "augment", "rationale": "train-fitted order-ten L-moment power features"},
    "MOM5": {"class": "control", "rationale": "train-fitted ordinary order-five moment weights"},
    "MOM10": {"class": "control", "rationale": "train-fitted ordinary order-ten moment weights"},
    "NAIVE": {"class": "control", "rationale": "unweighted standardized power features"},
}


def _transform(train: np.ndarray, other: np.ndarray, variant: str):
    if variant == "ORIGINAL":
        return train, other
    order = int(variant[-2:]) if variant in ("LM10", "MOM10") else 5
    center = train.mean(axis=0)
    scale = train.std(axis=0).clip(1e-8)
    z = (train - center) / scale
    if variant.startswith("LM"):
        moments = lmoments(train, order)
        lscale = np.maximum(np.abs(moments[1]), 1e-8)
        weights = np.stack([moments[r - 1] / lscale for r in range(3, order + 1)])
    elif variant.startswith("MOM"):
        weights = np.stack([np.mean(z ** r, axis=0) for r in range(3, order + 1)])
    else:
        weights = np.ones((order - 2, train.shape[1]))
    weights /= np.maximum(1.0, np.max(np.abs(weights), axis=0, keepdims=True))

    def apply(x):
        standardized = (x - center) / scale
        extra = [weights[i] * np.sign(standardized) * np.abs(standardized) ** power
                 for i, power in enumerate(range(3, order + 1))]
        return np.concatenate([x, *extra], axis=1)

    return apply(train), apply(other)


def _runner(data, seed, config, variants):
    train_x = data["train_features"]
    test_x = data["test_features"]
    results = {}
    for variant in variants:
        fit_x, score_x = _transform(train_x, test_x, variant)
        model = KMeans(n_clusters=config["n_clusters"], n_init=config["n_init"],
                       random_state=seed).fit(fit_x)
        results[variant] = {
            "output": {"predictions": model.predict(score_x)},
            "mechanism_active": variant != "ORIGINAL",
            "mechanism_inactive_reason": "unchanged reference estimator" if variant == "ORIGINAL" else None,
        }
    return results


def _scorer(variant, output, evaluator_data):
    labels = evaluator_data["test_labels"]
    predictions = output["predictions"]
    return {"ari": float(adjusted_rand_score(labels, predictions)), "coverage": 1.0}


def run_seed(seed: int, source_revision: str, source_fingerprint: str) -> dict:
    x, y = make_blobs(n_samples=800, centers=4, n_features=6, cluster_std=1.5,
                      random_state=seed)
    train_x, test_x, _train_y, test_y = train_test_split(
        x, y, test_size=.3, random_state=seed, stratify=y)
    config = {
        "n_clusters": 4,
        "n_init": 10,
        "data_generator": "sklearn.datasets.make_blobs",
        "n_samples": 800,
        "n_features": 6,
        "cluster_std": 1.5,
        "split": "70/30 stratified; seed-matched",
        "feature_adapter": "train-fitted moments weight signed powers r=3..order",
    }
    return run_adapter(
        experiment_id="cross_family_kmeans_protocol_v1",
        algorithm_id="CL-01",
        method="KMeans",
        reference_implementation="sklearn.cluster.KMeans",
        applicability=APPLICABILITY,
        runner=_runner,
        scorer=_scorer,
        data={"train_features": train_x, "test_features": test_x},
        evaluator_data={"test_labels": test_y},
        seed=seed,
        configuration=config,
        source_revision=source_revision,
        adapter_source_sha256=source_fingerprint,
    )


def main() -> None:
    source_revision = subprocess.check_output(
        ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    adapter_hash = hashlib.sha256()
    for path in (Path(__file__), ROOT / "src/lmoment_lifelong/benchmark_protocol.py",
                 ROOT / "src/lmoment_lifelong/statistics.py"):
        adapter_hash.update(str(path.relative_to(ROOT)).encode())
        adapter_hash.update(b"\0")
        adapter_hash.update(path.read_bytes())
    source_fingerprint = adapter_hash.hexdigest()
    records = [run_seed(seed, source_revision, source_fingerprint) for seed in (0, 1, 2)]
    payload = {
        "schema": 1,
        "experiment_id": "cross_family_kmeans_protocol_v1",
        "status": "synthetic_adapter_pilot_not_confirmatory",
        "variants": list(VARIANTS),
        "source_revision": source_revision,
        "adapter_source_sha256": source_fingerprint,
        "records": records,
        "limitations": [
            "synthetic make_blobs data only",
            "one algorithm in one task family",
            "three seeds; no tuning or confirmatory inference",
            "generic moment feature adaptation, not a canonical KMeans variant",
        ],
    }
    result_path = ROOT / "results/cross_family_lm_v2/kmeans_protocol_v1.json"
    manifest_path = ROOT / "docs/evidence/cross-family-lm-v2/manifest.json"
    if result_path.exists() or manifest_path.exists():
        raise FileExistsError("Versioned KMeans protocol artifacts already exist")
    result_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    result_path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    manifest = {
        "experiment_id": payload["experiment_id"],
        "source_revision": source_revision,
        "adapter_source_sha256": source_fingerprint,
        "result_path": str(result_path.relative_to(ROOT)),
        "result_bytes": result_path.stat().st_size,
        "result_sha256": hashlib.sha256(result_path.read_bytes()).hexdigest(),
        "seed_ids": [0, 1, 2],
        "logical_run_count": len(records) * len(VARIANTS),
        "variant_observation_count": sum(len(r["observations"]) for r in records),
        "status": payload["status"],
    }
    manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
