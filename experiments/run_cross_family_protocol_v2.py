"""Run a protocol-backed synthetic pilot across six unsupervised task families.

Each ORIGINAL branch calls its named reference implementation. Moment variants
are explicitly scoped augmentations, controls, or wrappers. Learner inputs and
evaluation targets use separate protocol arguments. This is a pilot, not a
confirmatory benchmark or a claim that these are canonical method variants.
"""
from __future__ import annotations

import hashlib
import importlib.metadata
import json
import platform
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
from sklearn.cluster import KMeans
from sklearn.datasets import make_blobs
from sklearn.decomposition import PCA, FastICA
from sklearn.ensemble import IsolationForest
from sklearn.metrics import (
    adjusted_rand_score,
    average_precision_score,
    mean_squared_error,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KernelDensity, LocalOutlierFactor
from sklearn.neural_network import MLPRegressor

from lmoment_lifelong.benchmark_protocol import run_adapter
from lmoment_lifelong.statistics import lmoments

ROOT = Path(__file__).resolve().parents[1]
VARIANTS = ("ORIGINAL", "LM5", "LM10", "MOM5", "MOM10", "NAIVE")
SEEDS = (0, 1, 2)
METHODS = (
    ("CL-01", "classical_clustering", "KMeans", "sklearn.cluster.KMeans"),
    ("DR-01", "representation", "PCA", "sklearn.decomposition.PCA"),
    ("IC-01", "representation", "FastICA", "sklearn.decomposition.FastICA"),
    ("AD-01", "anomaly_detection", "IsolationForest", "sklearn.ensemble.IsolationForest"),
    ("AD-02", "anomaly_detection", "LocalOutlierFactor", "sklearn.neighbors.LocalOutlierFactor(novelty=True)"),
    ("CD-01", "change_detection", "window_statistic_shift", "declared rolling-window reference detector"),
    ("DE-01", "density_estimation", "KernelDensity", "sklearn.neighbors.KernelDensity(kernel='gaussian')"),
    ("DL-01", "small_deep_learning", "MLPRegressor_autoencoder", "sklearn.neural_network.MLPRegressor"),
)


def applicability(method: str) -> dict[str, dict[str, str]]:
    result = {}
    for variant in VARIANTS:
        if variant == "ORIGINAL":
            cls, rationale = "reference", "unmodified named reference implementation"
        elif variant.startswith("MOM") or variant in ("NAIVE",):
            cls = "control"
            rationale = ("ordinary central-moment feature weights" if variant.startswith("MOM")
                         else ("Silverman rule-of-thumb bandwidth control" if method == "KernelDensity"
                               else "unweighted standardized signed-power feature augmentation"))
        elif method == "KernelDensity":
            cls, rationale = "wrapper", "L-moment shape adjusts KDE bandwidth; estimator is unchanged"
        elif method == "window_statistic_shift":
            cls, rationale = "core", "declared L-moment window signature is the detector score"
        else:
            cls, rationale = "augment", "train-fitted L-moment weights add input features to the reference"
        result[variant] = {"class": cls, "rationale": rationale}
    return result


def _features(train: np.ndarray, other: np.ndarray, variant: str):
    if variant == "ORIGINAL":
        return train, other
    order = int(variant[-2:]) if variant in ("LM10", "MOM10") else 5
    center = train.mean(axis=0)
    scale = train.std(axis=0).clip(1e-8)
    z = (train - center) / scale
    if variant.startswith("LM"):
        lm = lmoments(train, order)
        weights = np.stack([lm[r - 1] / np.maximum(np.abs(lm[1]), 1e-8)
                            for r in range(3, order + 1)])
    elif variant.startswith("MOM"):
        weights = np.stack([np.mean(z**r, axis=0) for r in range(3, order + 1)])
    else:
        weights = np.ones((order - 2, train.shape[1]))
    weights /= np.maximum(1.0, np.max(np.abs(weights), axis=0, keepdims=True))

    def apply(x):
        zx = (x - center) / scale
        additions = [weights[i] * np.sign(zx) * np.abs(zx) ** power
                     for i, power in enumerate(range(3, order + 1))]
        return np.concatenate([x, *additions], axis=1)

    return apply(train), apply(other)


def _fit_predict(method: str, train: np.ndarray, test: np.ndarray, seed: int,
                 config: dict) -> dict:
    if method == "KMeans":
        model = KMeans(n_clusters=config["n_clusters"], n_init=config["n_init"],
                       random_state=seed).fit(train)
        return {"predictions": model.predict(test)}
    if method == "PCA":
        model = PCA(n_components=config["n_components"], random_state=seed).fit(train)
        return {"reconstruction": model.inverse_transform(model.transform(test))[:, :config["raw_dim"]]}
    if method == "FastICA":
        model = FastICA(n_components=config["n_components"], whiten="unit-variance",
                        max_iter=config["max_iter"], tol=config["tol"],
                        random_state=seed).fit(train)
        return {"reconstruction": model.inverse_transform(model.transform(test))[:, :config["raw_dim"]]}
    if method == "IsolationForest":
        model = IsolationForest(n_estimators=config["n_estimators"], contamination="auto",
                                random_state=seed).fit(train)
        return {"anomaly_score": -model.score_samples(test)}
    if method == "LocalOutlierFactor":
        model = LocalOutlierFactor(n_neighbors=config["n_neighbors"], novelty=True,
                                   contamination="auto").fit(train)
        return {"anomaly_score": -model.score_samples(test)}
    if method == "MLPRegressor_autoencoder":
        model = MLPRegressor(hidden_layer_sizes=tuple(config["hidden_layer_sizes"]),
                             activation="relu", solver="adam", alpha=config["alpha"],
                             batch_size=config["batch_size"], max_iter=config["max_iter"],
                             early_stopping=True, n_iter_no_change=12,
                             random_state=seed).fit(train, train)
        return {"reconstruction": model.predict(test), "iterations": model.n_iter_}
    raise ValueError(f"Unsupported estimator: {method}")


def _estimator_runner(method: str):
    def runner(data, seed, config, variants):
        out = {}
        train, test = data["train_features"], data["test_features"]
        for variant in variants:
            a, b = _features(train, test, variant)
            prediction = _fit_predict(method, a, b, seed, config)
            out[variant] = {"output": prediction, "mechanism_active": variant != "ORIGINAL",
                            "mechanism_inactive_reason": "unchanged reference estimator" if variant == "ORIGINAL" else None}
        return out
    return runner


def _cluster_data(seed):
    x, y = make_blobs(n_samples=800, centers=4, n_features=6, cluster_std=1.5,
                      random_state=seed)
    train, test, _, labels = train_test_split(x, y, test_size=.30, random_state=seed,
                                               stratify=y)
    return {"train_features": train, "test_features": test}, {"test_labels": labels}, {
        "n_clusters": 4, "n_init": 10, "generator": "sklearn.make_blobs", "n": 800,
        "dimensions": 6, "cluster_std": 1.5, "split": "70/30 stratified",
    }


def _representation_data(seed):
    x, _ = make_blobs(n_samples=600, centers=5, n_features=8, cluster_std=2.0,
                      random_state=seed)
    train, test = train_test_split(x, test_size=.25, random_state=seed)
    return {"train_features": train, "test_features": test}, {"test_features": test}, {
        "generator": "sklearn.make_blobs", "n": 600, "dimensions": 8,
        "centers": 5, "split": "75/25",
    }


def _anomaly_data(seed):
    rng = np.random.default_rng(seed)
    normal = rng.normal(size=(700, 6))
    outliers = rng.uniform(-5, 5, size=(100, 6))
    x, y = np.vstack([normal, outliers]), np.r_[np.zeros(700, dtype=int), np.ones(100, dtype=int)]
    ix = rng.permutation(len(x))
    split = int(.65 * len(x))
    return {"train_features": x[ix[:split]], "test_features": x[ix[split:]]}, {
        "test_labels": y[ix[split:]]}, {"inliers": "700 N(0,I)", "outliers": "100 uniform[-5,5]^6",
        "split": "65/35 random", "n_estimators": 120, "n_neighbors": 25}


def _change_data(seed):
    rng = np.random.default_rng(seed)
    sequence = rng.normal(size=640)
    sequence[320:] += .85
    return {"sequence": sequence}, {"change_index": 320}, {
        "generator": "N(0,1), mean shift +0.85", "length": 640, "change_index": 320,
        "window": 64, "step": 8,
    }


def _change_runner(data, seed, config, variants):
    seq = data["sequence"]
    width, step = config["window"], config["step"]
    ends = list(range(2 * width, len(seq) + 1, step))
    outputs = {}
    for variant in variants:
        scores = []
        for end in ends:
            ref = seq[max(0, end - 2 * width):end - width]
            cur = seq[end - width:end]
            if len(ref) < width:
                continue
            if variant == "ORIGINAL":
                score = abs(float(cur.mean() - ref.mean())) / (float(ref.std()) + 1e-8)
            elif variant == "NAIVE":
                score = abs(float(np.median(cur) - np.median(ref))) / (float(np.median(np.abs(ref - np.median(ref))) + 1e-8))
            elif variant.startswith("MOM"):
                order = int(variant[-2:]) if variant.endswith("10") else 5
                center, scale = ref.mean(), ref.std() + 1e-8
                zr, zc = (ref - center) / scale, (cur - center) / scale
                mr = np.array([np.mean(zr**r) for r in range(1, order + 1)])
                mc = np.array([np.mean(zc**r) for r in range(1, order + 1)])
                score = np.linalg.norm(mc - mr) / (np.linalg.norm(mr) + 1e-8)
            else:
                order = 10 if variant == "LM10" else 5
                mr, mc = lmoments(ref, order).ravel(), lmoments(cur, order).ravel()
                score = np.linalg.norm(mc - mr) / (np.linalg.norm(mr) + 1e-8)
            scores.append(float(score))
        outputs[variant] = {"output": {"window_ends": np.asarray(ends[:len(scores)]),
                                        "scores": np.asarray(scores)},
                            "mechanism_active": variant != "ORIGINAL",
                            "mechanism_inactive_reason": "unchanged mean-shift detector" if variant == "ORIGINAL" else None}
    return outputs


def _density_data(seed):
    rng = np.random.default_rng(seed)
    x = np.r_[rng.normal(-1.2, .45, 500), rng.normal(1.0, .7, 500)][:, None]
    rng.shuffle(x)
    return {"train_features": x[:700], "test_features": x[700:]}, {
        "test_features": x[700:]}, {"generator": "two-component Gaussian mixture",
        "component_a": [-1.2, .45, 500], "component_b": [1.0, .7, 500],
        "split": "700/300", "kernel": "gaussian"}


def _density_runner(data, seed, config, variants):
    train, test = data["train_features"], data["test_features"]
    base_scale = float(train.std())
    out = {}
    for variant in variants:
        if variant == "ORIGINAL":
            bandwidth = .35 * base_scale
        elif variant.startswith("LM"):
            order = 10 if variant == "LM10" else 5
            lm = lmoments(train, order).ravel()
            shape = np.linalg.norm(lm[2:]) / (abs(lm[1]) + 1e-8)
            bandwidth = .35 * abs(lm[1]) * np.clip(1 + shape, .5, 2.0)
        elif variant.startswith("MOM"):
            order = 10 if variant == "MOM10" else 5
            z = ((train - train.mean()) / (base_scale + 1e-8)).ravel()
            shape = np.linalg.norm([np.mean(z**r) for r in range(3, order + 1)])
            bandwidth = .35 * base_scale * np.clip(1 + shape, .5, 2.0)
        else:
            bandwidth = 1.06 * base_scale * len(train) ** (-1 / 5)
        model = KernelDensity(kernel="gaussian", bandwidth=max(float(bandwidth), 1e-3)).fit(train)
        out[variant] = {"output": {"log_density": model.score_samples(test),
                                   "bandwidth": float(bandwidth)},
                        "mechanism_active": variant != "ORIGINAL",
                        "mechanism_inactive_reason": "fixed reference bandwidth" if variant == "ORIGINAL" else None}
    return out


def _score(method, variant, output, evaluator):
    if method == "KMeans":
        return {"ari": float(adjusted_rand_score(evaluator["test_labels"], output["predictions"])),
                "coverage": 1.0}
    if method in ("PCA", "FastICA", "MLPRegressor_autoencoder"):
        raw = evaluator["test_features"]
        result = {"reconstruction_mse": float(mean_squared_error(
            raw, output["reconstruction"][:, :raw.shape[1]]))}
        if "iterations" in output:
            result["iterations"] = int(output["iterations"])
        return result
    if method in ("IsolationForest", "LocalOutlierFactor"):
        labels, score = evaluator["test_labels"], output["anomaly_score"]
        return {"roc_auc": float(roc_auc_score(labels, score)),
                "average_precision": float(average_precision_score(labels, score))}
    if method == "KernelDensity":
        return {"heldout_mean_log_density": float(np.mean(output["log_density"])),
                "bandwidth": output["bandwidth"]}
    if method == "window_statistic_shift":
        ends, scores = output["window_ends"], output["scores"]
        change = evaluator["change_index"]
        pre = ends <= change
        cal_end = max(1, int(.65 * int(pre.sum())))
        calibration = scores[pre][:cal_end]
        stable_eval = scores[pre][cal_end:]
        threshold = float(np.max(calibration))
        post = (ends > change) & (scores > threshold)
        alarm = int(ends[post][0]) if np.any(post) else None
        false_alarms = int(np.sum(stable_eval > threshold))
        return {"detected": alarm is not None,
                "detection_delay": None if alarm is None else max(0, alarm - change),
                "stable_false_alarms": false_alarms,
                "stable_false_alarm_rate": float(false_alarms / len(stable_eval)) if len(stable_eval) else 0.0}
    raise ValueError(method)


def _source_sha256() -> str:
    digest = hashlib.sha256()
    for path in (Path(__file__), ROOT / "src/lmoment_lifelong/benchmark_protocol.py",
                 ROOT / "src/lmoment_lifelong/statistics.py"):
        digest.update(str(path.relative_to(ROOT)).encode())
        digest.update(b"\0")
        digest.update(path.read_bytes())
    return digest.hexdigest()


def main():
    started = time.time()
    source_revision = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT,
                                               text=True).strip()
    source_sha = _source_sha256()
    records = []
    for seed in SEEDS:
        for algorithm_id, family, method, reference in METHODS:
            if method == "KMeans":
                data, evaluator, config = _cluster_data(seed)
                runner = _estimator_runner(method)
            elif method in ("PCA", "FastICA"):
                data, evaluator, config = _representation_data(seed)
                config.update({"n_components": 4, "raw_dim": 8, "max_iter": 1000, "tol": .001})
                runner = _estimator_runner(method)
            elif method in ("IsolationForest", "LocalOutlierFactor"):
                data, evaluator, config = _anomaly_data(seed)
                config.update({"n_estimators": 120, "n_neighbors": 25})
                runner = _estimator_runner(method)
            elif method == "window_statistic_shift":
                data, evaluator, config = _change_data(seed)
                runner = _change_runner
            elif method == "KernelDensity":
                data, evaluator, config = _density_data(seed)
                runner = _density_runner
            else:
                data, evaluator, config = _representation_data(seed)
                config.update({"hidden_layer_sizes": [24, 6, 24], "raw_dim": 8,
                               "alpha": .001, "batch_size": 64, "max_iter": 120})
                runner = _estimator_runner(method)
            t0 = time.monotonic()
            row = run_adapter(
                experiment_id="cross_family_protocol_v2", algorithm_id=algorithm_id,
                method=method, reference_implementation=reference,
                applicability=applicability(method), runner=runner,
                scorer=lambda v, out, ev, method=method: _score(method, v, out, ev),
                data=data, evaluator_data=evaluator, seed=seed,
                configuration=config, source_revision=source_revision,
                adapter_source_sha256=source_sha,
            )
            row.update({"family": family, "elapsed_seconds": time.monotonic() - t0})
            records.append(row)
    payload = {
        "schema": 1, "experiment_id": "cross_family_protocol_v2",
        "status": "synthetic_cross_family_pilot_not_confirmatory",
        "source_revision": source_revision, "adapter_source_sha256": source_sha,
        "python": sys.version, "platform": platform.platform(),
        "numpy": np.__version__, "scipy": importlib.metadata.version("scipy"),
        "scikit_learn": importlib.metadata.version("scikit-learn"),
        "seeds": list(SEEDS), "variants": list(VARIANTS), "methods": [
            {"algorithm_id": a, "family": f, "method": m, "reference": r}
            for a, f, m, r in METHODS],
        "limitations": [
            "synthetic data only; no external dataset replication",
            "three seeds per method; fixed configurations and no tuning",
            "moment interventions are generic feature augmentation or bandwidth/window wrappers, not canonical adaptations",
            "no causal or confirmatory inference; the pilot can reveal failures but not establish broad advantage",
            "the MLPRegressor autoencoder is a small reconstruction baseline, not a deep generative model",
        ], "started_unix": started, "records": records,
    }
    output = ROOT / "results/cross_family_lm_v4/protocol_pilot.json"
    manifest_path = ROOT / "docs/evidence/cross-family-lm-v4/manifest.json"
    if output.exists() or manifest_path.exists():
        raise FileExistsError("Versioned cross-family v3 artifacts already exist")
    output.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    encoded = json.dumps(payload, indent=2, sort_keys=True) + "\n"
    output.write_text(encoded)
    manifest = {
        "experiment_id": payload["experiment_id"], "status": payload["status"],
        "source_revision": source_revision, "adapter_source_sha256": source_sha,
        "result_path": str(output.relative_to(ROOT)), "result_bytes": output.stat().st_size,
        "result_sha256": hashlib.sha256(output.read_bytes()).hexdigest(),
        "method_count": len(METHODS), "seed_count": len(SEEDS),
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
