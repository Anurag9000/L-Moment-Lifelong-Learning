"""Run LM benchmark adapters on UCI Wine and Optdigits data.

This small real-data pilot complements synthetic mechanism checks; it is not
confirmatory evidence. Target labels are used only for a stratified split and
held-out scoring, never passed to adapter learners.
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
import urllib.request
import warnings
from pathlib import Path

import numpy as np
from sklearn.cluster import Birch, KMeans, MiniBatchKMeans
from sklearn.datasets import load_wine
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
from sklearn.preprocessing import StandardScaler

from lmoment_lifelong.benchmark_protocol import content_hash, run_adapter
from lmoment_lifelong.statistics import lmoments

ROOT = Path(__file__).resolve().parents[1]
SEEDS = (0, 1, 2)
VARIANTS = ("ORIGINAL", "LM5", "LM10", "MOM5", "MOM10", "NAIVE")
DATASETS = {
    "wine": {
        "loader": load_wine,
        "source": "scikit-learn bundled copy of UCI Wine Data Set",
        "source_url": "https://archive.ics.uci.edu/dataset/109/wine",
        "dataset_docs": "https://scikit-learn.org/stable/modules/generated/sklearn.datasets.load_wine.html",
        "anomaly_class": 2,
        "class_count": 3,
    },
    "digits": {
        "loader": None,
        "source": "UCI Optical Recognition of Handwritten Digits official train/test files",
        "source_url": "https://archive.ics.uci.edu/dataset/80/optical+recognition+of+handwritten+digits",
        "dataset_docs": "https://archive.ics.uci.edu/dataset/80/optical+recognition+of+handwritten+digits",
        "anomaly_class": 0,
        "class_count": 10,
        "files": {
            "train": "https://archive.ics.uci.edu/ml/machine-learning-databases/optdigits/optdigits.tra",
            "test": "https://archive.ics.uci.edu/ml/machine-learning-databases/optdigits/optdigits.tes",
        },
    },
}
METHODS = (
    ("CL-01", "KMeans", "sklearn.cluster.KMeans"),
    ("CL-02", "MiniBatchKMeans", "sklearn.cluster.MiniBatchKMeans"),
    ("CL-08", "Birch", "sklearn.cluster.Birch"),
    ("DR-01", "PCA", "sklearn.decomposition.PCA"),
    ("DR-02", "FastICA", "sklearn.decomposition.FastICA"),
    ("AD-01", "IsolationForest", "sklearn.ensemble.IsolationForest"),
    ("AD-02", "LocalOutlierFactor", "sklearn.neighbors.LocalOutlierFactor(novelty=True)"),
    ("DE-01", "KernelDensity", "sklearn.neighbors.KernelDensity(kernel='gaussian')"),
    ("DL-06", "MLPRegressor_autoencoder", "sklearn.neural_network.MLPRegressor"),
)


def _applicability(method: str) -> dict:
    rows = {}
    for variant in VARIANTS:
        if variant == "ORIGINAL":
            cls, rationale = "reference", "unmodified named reference estimator"
        elif variant.startswith("MOM"):
            cls, rationale = "control", "train-fitted ordinary central-moment power weights"
        elif variant == "NAIVE":
            cls, rationale = "control", "unweighted standardized signed-power features"
        elif method == "KernelDensity":
            cls, rationale = "wrapper", "L-moment shape changes bandwidth; KDE estimator unchanged"
        else:
            cls, rationale = "augment", "train-fitted L-moment weights add standardized power features"
        rows[variant] = {"class": cls, "rationale": rationale}
    return rows


def _augment(train: np.ndarray, other: np.ndarray, variant: str):
    if variant == "ORIGINAL":
        return train, other
    order = 10 if variant in ("LM10", "MOM10") else 5
    center = train.mean(axis=0)
    scale = train.std(axis=0).clip(1e-8)
    z = (train - center) / scale
    if variant.startswith("LM"):
        moments = lmoments(train, order)
        weights = np.stack([moments[r - 1] / np.maximum(np.abs(moments[1]), 1e-8)
                            for r in range(3, order + 1)])
    elif variant.startswith("MOM"):
        weights = np.stack([np.mean(z**r, axis=0) for r in range(3, order + 1)])
    else:
        weights = np.ones((order - 2, train.shape[1]))
    weights /= np.maximum(1.0, np.max(np.abs(weights), axis=0, keepdims=True))

    powers = tuple(range(3, order + 1))

    def power_terms(x):
        zx = (x - center) / scale
        return [(weights[i] * np.sign(zx) * np.abs(zx) ** power).mean(axis=1, keepdims=True)
                for i, power in enumerate(powers)]

    train_terms = power_terms(train)
    power_scales = []
    for term in train_terms:
        term_scale = float(np.std(term))
        power_scales.append(term_scale if np.isfinite(term_scale) and term_scale > 1e-8 else 1.0)

    def apply(x):
        higher = [np.clip(term / power_scales[i], -8.0, 8.0)
                  for i, term in enumerate(power_terms(x))]
        if not all(np.isfinite(term).all() for term in higher):
            raise FloatingPointError("Non-finite train-scaled higher-moment feature")
        return np.concatenate([x, *higher], axis=1)

    return apply(train), apply(other)


def _parse_optdigits(path: Path) -> np.ndarray:
    rows = np.loadtxt(path, delimiter=",", dtype=np.int64)
    if rows.ndim != 2 or rows.shape[1] != 65:
        raise ValueError(f"Expected 64 features and a class label in {path}")
    if np.any((rows[:, :64] < 0) | (rows[:, :64] > 16)) or np.any((rows[:, 64] < 0) | (rows[:, 64] > 9)):
        raise ValueError(f"Out-of-range UCI Optdigits value in {path}")
    return rows


def _download_optdigits(cache_dir: Path) -> tuple[np.ndarray, np.ndarray, dict]:
    cache_dir.mkdir(parents=True, exist_ok=True)
    records, arrays = {}, {}
    for partition, suffix, expected_rows in (("train", "tra", 3823), ("test", "tes", 1797)):
        path = cache_dir / f"optdigits.{suffix}"
        if not path.exists():
            temporary = path.with_suffix(path.suffix + ".download")
            with urllib.request.urlopen(DATASETS["digits"]["files"][partition], timeout=60) as response:
                temporary.write_bytes(response.read())
            temporary.replace(path)
        arrays[partition] = _parse_optdigits(path)
        if len(arrays[partition]) != expected_rows:
            raise ValueError(f"Unexpected UCI Optdigits {partition} row count")
        records[partition] = {
            "filename": path.name,
            "url": DATASETS["digits"]["files"][partition],
            "bytes": path.stat().st_size,
            "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        }
    return arrays["train"], arrays["test"], records


def _sample_training_rows(rows: np.ndarray, seed: int, limit: int = 800) -> tuple[np.ndarray, np.ndarray]:
    """Take a fixed-size, target-independent subset from the official train file."""
    if limit <= 0 or limit > len(rows):
        raise ValueError("Training subset limit must be within available rows")
    chosen = np.sort(np.random.default_rng(seed).choice(len(rows), size=limit, replace=False))
    return rows[chosen], chosen


def _dataset_split(dataset: str, seed: int, cache_dir: Path | None = None):
    spec = DATASETS[dataset]
    source_files = {}
    if dataset == "digits":
        if cache_dir is None:
            cache_dir = Path.home() / ".cache/lmoment_lifelong_learning/datasets/optdigits"
        train_rows, test_rows, source_files = _download_optdigits(cache_dir)
        source_train_count = len(train_rows)
        source_feature_data = np.vstack((train_rows[:, :64], test_rows[:, :64])).astype(np.float64)
        train_rows, selected_rows = _sample_training_rows(train_rows, seed)
        train_x = train_rows[:, :64].astype(np.float64)
        test_x, test_y = test_rows[:, :64].astype(np.float64), test_rows[:, 64]
        raw_dim = train_x.shape[1]
        declared_dataset_shape = [source_train_count + len(test_x), raw_dim]
        split_description = "official UCI optdigits.tra/optdigits.tes partition; no reshuffling"
        subset_metadata = {
            "source_train_count": source_train_count,
            "training_rows_used": len(selected_rows),
            "training_subset_policy": "800-row seeded random subset without replacement from official training file; target-independent",
            "training_subset_indices_sha256": content_hash(selected_rows),
        }
    else:
        bunch = spec["loader"]()
        x = np.asarray(bunch.data, dtype=np.float64)
        y = np.asarray(bunch.target)
        train_x, test_x, _train_y, test_y = train_test_split(
            x, y, test_size=.30, random_state=seed, stratify=y)
        source_feature_data = x
        raw_dim = x.shape[1]
        declared_dataset_shape = list(x.shape)
        split_description = "70/30 stratified train/test split; labels are not passed to learners"
        subset_metadata = {"source_train_count": len(train_x),
                           "training_rows_used": len(train_x),
                           "training_subset_policy": "all rows in seeded stratified training partition"}
    scaler = StandardScaler().fit(train_x)
    train_x = scaler.transform(train_x)
    test_x = scaler.transform(test_x)
    metadata = {
        "dataset_id": dataset,
        "dataset_source": spec["source"],
        "dataset_source_url": spec["source_url"],
        "dataset_docs": spec["dataset_docs"],
        "dataset_shape": declared_dataset_shape,
        "feature_sha256": content_hash(source_feature_data),
        "source_file_receipts": source_files,
        "preprocessing": "StandardScaler fit on train partition only",
        "split": split_description,
        **subset_metadata,
        "n_components": min(12, max(2, raw_dim // 2)),
        "n_clusters": int(spec["class_count"]),
        "anomaly_target_policy": "predeclared one-class-versus-rest evaluation; labels scorer-only",
    }
    return train_x, test_x, test_y, metadata


def _fit_method(method: str, train: np.ndarray, test: np.ndarray,
                config: dict, seed: int) -> dict:
    raw_dim = config.get("raw_dim", train.shape[1])
    if method == "KMeans":
        model = KMeans(n_clusters=config["n_clusters"], n_init=10,
                       random_state=seed).fit(train)
        return {"predictions": model.predict(test)}
    if method == "MiniBatchKMeans":
        model = MiniBatchKMeans(
            n_clusters=config["n_clusters"], n_init=10, batch_size=128,
            max_iter=300, random_state=seed, reassignment_ratio=0.01,
        ).fit(train)
        return {"predictions": model.predict(test),
                "iterations": int(model.n_iter_),
                "inertia": float(model.inertia_)}
    if method == "Birch":
        model = Birch(n_clusters=config["n_clusters"], threshold=0.5,
                      branching_factor=50).fit(train)
        return {"predictions": model.predict(test),
                "subcluster_count": len(model.subcluster_centers_)}
    if method == "PCA":
        model = PCA(n_components=config["n_components"], random_state=seed).fit(train)
        reconstructed = model.inverse_transform(model.transform(test))
        return {"reconstruction": reconstructed[:, :raw_dim]}
    if method == "FastICA":
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            model = FastICA(n_components=config["n_components"], whiten="unit-variance",
                            max_iter=1000, tol=1e-3, random_state=seed).fit(train)
        reconstructed = model.inverse_transform(model.transform(test))
        return {"reconstruction": reconstructed[:, :raw_dim],
                "iterations": int(model.n_iter_),
                "converged": bool(model.n_iter_ < 1000),
                "warning_messages": [str(item.message) for item in caught]}
    if method == "IsolationForest":
        model = IsolationForest(n_estimators=120, contamination="auto",
                                random_state=seed).fit(train)
        return {"anomaly_score": -model.score_samples(test)}
    if method == "LocalOutlierFactor":
        model = LocalOutlierFactor(n_neighbors=25, novelty=True,
                                   contamination="auto").fit(train)
        return {"anomaly_score": -model.score_samples(test)}
    if method == "MLPRegressor_autoencoder":
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            model = MLPRegressor(
                hidden_layer_sizes=tuple(config["hidden_layer_sizes"]), activation="relu",
                solver="adam", alpha=1e-3, batch_size=64, max_iter=250,
                early_stopping=True, n_iter_no_change=12, random_state=seed,
            ).fit(train, train)
        return {"reconstruction": model.predict(test)[:, :raw_dim],
                "iterations": int(model.n_iter_),
                "hit_iteration_limit": bool(model.n_iter_ >= 250),
                "warning_messages": [str(item.message) for item in caught]}
    raise ValueError(method)


def _estimator_runner(method: str):
    def runner(data, seed, config, variants):
        out = {}
        train, test = data["train_features"], data["test_features"]
        for variant in variants:
            a, b = _augment(train, test, variant)
            prediction = _fit_method(method, a, b, config, seed)
            out[variant] = {
                "output": prediction,
                "mechanism_active": variant != "ORIGINAL",
                "mechanism_inactive_reason": "unchanged reference estimator" if variant == "ORIGINAL" else None,
            }
        return out
    return runner


def _kde_runner(data, seed, config, variants):
    train, test = data["train_features"], data["test_features"]
    dimension = train.shape[1]
    scale = max(float(np.mean(train.std(axis=0))), 1e-8)
    base = scale * len(train) ** (-1 / (dimension + 4))
    out = {}
    for variant in variants:
        if variant == "ORIGINAL":
            bandwidth = .9 * base
        elif variant in ("LM5", "LM10"):
            order = 10 if variant == "LM10" else 5
            lm = lmoments(train, order)
            shape = float(np.mean(np.linalg.norm(lm[2:], axis=0) /
                                  np.maximum(np.abs(lm[1]), 1e-8)))
            bandwidth = .9 * base * np.clip(1 + shape, .5, 2.0)
        elif variant in ("MOM5", "MOM10"):
            order = 10 if variant == "MOM10" else 5
            z = (train - train.mean(axis=0)) / train.std(axis=0).clip(1e-8)
            shape = float(np.mean([np.mean(z**r) for r in range(3, order + 1)]))
            bandwidth = .9 * base * np.clip(1 + abs(shape), .5, 2.0)
        else:
            bandwidth = 1.06 * base
        model = KernelDensity(kernel="gaussian", bandwidth=max(float(bandwidth), 1e-3)).fit(train)
        out[variant] = {
            "output": {"log_density": model.score_samples(test), "bandwidth": float(bandwidth)},
            "mechanism_active": variant != "ORIGINAL",
            "mechanism_inactive_reason": "fixed Scott-style reference bandwidth" if variant == "ORIGINAL" else None,
        }
    return out


def _scorer(method: str, anomaly_label: int):
    def score(variant, output, evaluator):
        if method in ("KMeans", "MiniBatchKMeans", "Birch"):
            metrics = {"heldout_ari": float(adjusted_rand_score(
                evaluator["test_labels"], output["predictions"])), "coverage": 1.0}
            metrics.update({key: value for key, value in output.items()
                            if key in ("iterations", "inertia", "subcluster_count")})
            return metrics
        if method in ("PCA", "FastICA", "MLPRegressor_autoencoder"):
            metrics = {"reconstruction_mse": float(mean_squared_error(
                evaluator["test_features"], output["reconstruction"]))}
            for key in ("iterations", "converged", "hit_iteration_limit"):
                if key in output:
                    metrics[key] = output[key]
            metrics["warning_count"] = len(output.get("warning_messages", []))
            return metrics
        if method in ("IsolationForest", "LocalOutlierFactor"):
            labels = evaluator["anomaly_labels"]
            scores = output["anomaly_score"]
            return {"roc_auc": float(roc_auc_score(labels, scores)),
                    "average_precision": float(average_precision_score(labels, scores))}
        if method == "KernelDensity":
            return {"heldout_mean_log_density": float(np.mean(output["log_density"])),
                    "bandwidth": output["bandwidth"]}
        raise ValueError(method)
    return score


def _source_sha256() -> str:
    digest = hashlib.sha256()
    for path in (Path(__file__).resolve(), ROOT / "src/lmoment_lifelong/benchmark_protocol.py",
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
    dataset_specs = {}
    for dataset in DATASETS:
        for seed in SEEDS:
            train, test, test_y, metadata = _dataset_split(dataset, seed)
            anomaly_label = DATASETS[dataset]["anomaly_class"]
            learner_metadata = {key: value for key, value in metadata.items()
                                if key != "source_file_receipts"}
            if dataset not in dataset_specs:
                dataset_specs[dataset] = {
                    key: metadata[key] for key in (
                        "dataset_id", "dataset_source", "dataset_source_url",
                        "dataset_docs", "dataset_shape", "feature_sha256",
                        "source_file_receipts", "preprocessing", "split",
                    )
                } | {
                    "source_train_count": metadata["source_train_count"],
                    "training_rows_used": metadata["training_rows_used"],
                    "training_subset_policy": metadata["training_subset_policy"],
                    "anomaly_evaluation_class": anomaly_label,
                }
            for algorithm_id, method, reference in METHODS:
                if method == "KernelDensity":
                    # Density baseline is evaluated in a train-fitted two-PC space.
                    reducer = PCA(n_components=2, random_state=seed).fit(train)
                    train_method = reducer.transform(train)
                    test_method = reducer.transform(test)
                    data = {"train_features": train_method, "test_features": test_method}
                    evaluator = {"test_features": test_method}
                    runner = _kde_runner
                    config = {"dataset": dataset, **learner_metadata, "input_projection": "train-fitted PCA, 2 components",
                              "kernel": "gaussian", "bandwidth_rule": "fixed by variant"}
                else:
                    data = {"train_features": train, "test_features": test}
                    if method in ("KMeans", "MiniBatchKMeans", "Birch"):
                        evaluator = {"test_labels": test_y}
                        config = {"dataset": dataset, **learner_metadata,
                                  "n_init": 10 if method != "Birch" else None,
                                  "batch_size": 128 if method == "MiniBatchKMeans" else None,
                                  "threshold": 0.5 if method == "Birch" else None,
                                  "moment_feature_scaling": "per-order weighted power pooled across features; training-standard-deviation scaled and clipped at 8"}
                    elif method in ("PCA", "FastICA"):
                        evaluator = {"test_features": test}
                        config = {"dataset": dataset, **learner_metadata,
                                  "raw_dim": int(train.shape[1]),
                                  "moment_feature_scaling": "per-order weighted power pooled across features; training-standard-deviation scaled and clipped at 8"}
                    elif method in ("IsolationForest", "LocalOutlierFactor"):
                        evaluator = {"anomaly_labels": (test_y == anomaly_label).astype(np.int64)}
                        config = {"dataset": dataset, **learner_metadata,
                                  "n_estimators": 120, "n_neighbors": 25,
                                  "moment_feature_scaling": "per-order weighted power pooled across features; training-standard-deviation scaled and clipped at 8",
                                  "anomaly_target_selection": "evaluator-only one-class-versus-rest"}
                    else:
                        evaluator = {"test_features": test}
                        hidden = max(4, train.shape[1] // 2)
                        config = {"dataset": dataset, **learner_metadata,
                                  "raw_dim": int(train.shape[1]),
                                  "hidden_layer_sizes": [hidden, max(2, hidden // 4), hidden],
                                  "moment_feature_scaling": "per-order weighted power pooled across features; training-standard-deviation scaled and clipped at 8",
                                  "training_target": "input-as-target reconstruction",
                                  "max_iter": 250}
                    runner = _estimator_runner(method)
                t0 = time.monotonic()
                record = run_adapter(
                    experiment_id="cross_family_real_data_protocol_v1",
                    algorithm_id=f"{dataset.upper()}:{algorithm_id}", method=method,
                    reference_implementation=reference,
                    applicability=_applicability(method), runner=runner,
                    scorer=_scorer(method, anomaly_label), data=data,
                    evaluator_data=evaluator, seed=seed, configuration=config,
                    source_revision=source_revision, adapter_source_sha256=source_sha,
                )
                record["dataset_id"] = dataset
                record["family"] = ({"KMeans": "classical_clustering",
                                     "MiniBatchKMeans": "classical_clustering",
                                     "Birch": "classical_clustering", "PCA": "representation",
                                     "FastICA": "representation", "IsolationForest": "anomaly_detection",
                                     "LocalOutlierFactor": "anomaly_detection", "KernelDensity": "density_estimation",
                                     "MLPRegressor_autoencoder": "small_deep_learning"}[method])
                record["elapsed_seconds"] = time.monotonic() - t0
                records.append(record)
    payload = {
        "schema": 1,
        "experiment_id": "cross_family_real_data_protocol_v3",
        "status": "real_bundled_dataset_exploratory_pilot_not_confirmatory",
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
        "methods": [{"algorithm_id": i, "method": m, "reference": r}
                    for i, m, r in METHODS],
        "datasets": dataset_specs,
        "interpretation_notes": [
            "Target labels are used for stratified splitting and held-out scoring only; adapter runners receive feature arrays, not target arrays.",
            "Clustering methods are evaluated with held-out ARI; the predeclared dataset class count is used as K.",
            "MiniBatchKMeans uses fixed batch_size 128, 300 iterations maximum and ten initializations; Birch uses threshold 0.5 and branching_factor 50.",
            "Anomaly metrics use a fixed one-class-versus-rest label policy chosen before scoring and are not a natural anomaly ground truth.",
            "KDE uses a train-fitted two-component PCA projection and fixed, untuned bandwidth rules.",
            "MLPRegressor is a small input-as-target reconstruction baseline; convergence and iteration-limit flags are reported.",
        ],
        "limitations": [
            "Wine is a small scikit-learn copy of UCI Wine and Digits is the official UCI Optdigits source; only two small datasets and two broad data types are covered.",
            "Digits uses official UCI train/test files; each run takes a target-independent 800-row sample from the official training file, retaining the complete official test file.",
            "Three seeds per dataset-method, no hyperparameter search, and no confirmatory inference.",
            "Moment interventions are generic train-fitted feature augmentation or a fixed density-bandwidth wrapper, not canonical adaptations.",
            "The change-detection family remains evaluated only on the separately reported synthetic controlled stream, not a real time series.",
            "Large-scale vision, graph, NLP, generative, temporal, and self-supervised methods remain unimplemented or unvalidated.",
        ],
        "prior_attempt_history": [
            {
                "source_revision": "e3b26ea6bfdb4295c9f63f506307896e5027a668",
                "status": "failed_before_artifact_creation",
                "diagnostic": "KeyError: raw_dim while dispatching KMeans; shared fit helper accessed a reconstruction-only setting.",
            },
            {
                "source_revision": "c850bab9702d7f747f09384f7aec776a91b5debb",
                "status": "failed_before_artifact_creation",
                "diagnostic": "FastICA failed with a NaN entry on the high-dimensional Digits LM10 expansion.",
            },
            {
                "source_revision": "aea7fccec22eab275a46ebf7a2563432b4f6cf83",
                "status": "completed_but_superseded",
                "diagnostic": "Unbounded held-out higher-order features yielded extremely large Digits NAIVE reconstruction errors; retained in cross_family_real_v1.",
            },
        ],
        "started_unix": started,
        "records": records,
    }
    result_path = ROOT / "results/cross_family_real_v3/protocol_runs.json"
    manifest_path = ROOT / "docs/evidence/cross-family-real-v3/manifest.json"
    if result_path.exists() or manifest_path.exists():
        raise FileExistsError("Versioned real-data pilot artifacts already exist")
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
        "dataset_count": len(DATASETS),
        "method_count": len(METHODS),
        "seed_count": len(SEEDS),
        "logical_run_count": sum(len(record["observations"]) for record in records),
        "variant_observation_count": sum(len(record["observations"]) for record in records),
        "not_applicable_count": sum(observation["status"] == "not_applicable"
                                     for record in records for observation in record["observations"]),
        "started_unix": started,
    }
    manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
