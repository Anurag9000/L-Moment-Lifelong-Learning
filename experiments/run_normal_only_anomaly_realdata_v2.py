"""Run normal-only novelty detection on Wine and official UCI Optdigits.

Targets are used only by the declared protocol to select inlier training rows,
form the held-out one-class-versus-rest evaluator, and record provenance. The
anomaly estimators receive normal-only feature matrices without labels.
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
from sklearn.covariance import EllipticEnvelope
from sklearn.datasets import load_wine
from sklearn.ensemble import IsolationForest
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.neighbors import LocalOutlierFactor
from sklearn.preprocessing import StandardScaler
from sklearn.svm import OneClassSVM

from lmoment_lifelong.benchmark_protocol import content_hash, run_adapter

ROOT = Path(__file__).resolve().parents[1]
BASE = runpy.run_path(str(ROOT / "experiments/run_real_data_protocol_v3.py"))
SEEDS = BASE["SEEDS"]
VARIANTS = BASE["VARIANTS"]
METHODS = (
    ("AD-01", "IsolationForest", "sklearn.ensemble.IsolationForest"),
    ("AD-02", "LocalOutlierFactor", "sklearn.neighbors.LocalOutlierFactor(novelty=True)"),
    ("AD-03", "OneClassSVM", "sklearn.svm.OneClassSVM"),
    ("AD-04", "EllipticEnvelope", "sklearn.covariance.EllipticEnvelope"),
)
ESTIMATOR_PARAMETERS = {
    "IsolationForest": {"n_estimators": 200, "contamination": "auto", "n_jobs": 1},
    "LocalOutlierFactor": {"n_neighbors": 25, "novelty": True,
                           "contamination": "auto", "n_jobs": 1},
    "OneClassSVM": {"kernel": "rbf", "gamma": "scale", "nu": 0.1},
    "EllipticEnvelope": {"contamination": 0.1, "support_fraction": None},
}


def _normal_only_split(dataset: str, seed: int):
    spec = BASE["DATASETS"][dataset]
    if dataset == "wine":
        bunch = load_wine()
        features = np.asarray(bunch.data, dtype=np.float64)
        target = np.asarray(bunch.target, dtype=np.int64)
        train_rows, test_rows = train_test_split(
            np.arange(len(target)), test_size=.30, random_state=seed, stratify=target)
        train_x, test_x = features[train_rows], features[test_rows]
        train_y, test_y = target[train_rows], target[test_rows]
        source_train_rows = train_rows.astype(np.int64)
        source_feature_data = features
        receipts = {}
        dataset_shape = list(features.shape)
        split = "70/30 stratified split; training labels used only to select declared inlier class"
        source_train_count = len(train_x)
    else:
        raw_train_rows, test_rows, receipts = BASE["_download_optdigits"](
            Path.home() / ".cache/lmoment_lifelong_learning/datasets/optdigits")
        train_rows, source_train_rows = BASE["_sample_training_rows"](raw_train_rows, seed)
        train_x = train_rows[:, :64].astype(np.float64)
        train_y = train_rows[:, 64].astype(np.int64)
        test_x = test_rows[:, :64].astype(np.float64)
        test_y = test_rows[:, 64].astype(np.int64)
        source_feature_data = np.vstack((raw_train_rows[:, :64], test_rows[:, :64])).astype(np.float64)
        dataset_shape = [len(raw_train_rows) + len(test_x), 64]
        split = "official UCI train/test partitions; 800-row target-independent training subset; select declared inliers from subset"
        source_train_count = len(raw_train_rows)
    anomaly_class = int(spec["anomaly_class"])
    inlier_mask = train_y != anomaly_class
    if not inlier_mask.any() or inlier_mask.all():
        raise ValueError(f"Invalid inlier/outlier partition for {dataset} seed {seed}")
    normal_train = train_x[inlier_mask]
    scaler = StandardScaler().fit(normal_train)
    normal_train = scaler.transform(normal_train)
    test_features = scaler.transform(test_x)
    metadata = {
        "dataset_id": dataset,
        "dataset_source": spec["source"],
        "dataset_source_url": spec["source_url"],
        "dataset_docs": spec["dataset_docs"],
        "dataset_shape": dataset_shape,
        "feature_sha256": content_hash(source_feature_data),
        "source_file_receipts": receipts,
        "preprocessing": "StandardScaler fitted only on normal training rows",
        "split": split,
        "source_train_count": source_train_count,
        "training_rows_used": len(train_y),
        "inlier_training_count": len(normal_train),
        "inlier_training_fraction": float(inlier_mask.mean()),
        "inlier_class": "all classes except predeclared evaluator anomaly class",
        "anomaly_class": anomaly_class,
        "training_subset_indices_sha256": content_hash(source_train_rows),
        "normal_training_features_sha256": content_hash(normal_train),
        "test_features_sha256": content_hash(test_features),
    }
    evaluator = {"anomaly_labels": (test_y == anomaly_class).astype(np.int64)}
    data = {"normal_train_features": normal_train, "test_features": test_features}
    return data, evaluator, metadata


def _applicability(method: str) -> dict:
    return {
        "ORIGINAL": {"class": "reference", "rationale": "unchanged named novelty detector"},
        "LM5": {"class": "augment", "rationale": "normal-training-only fitted order-five features"},
        "LM10": {"class": "augment", "rationale": "normal-training-only fitted order-ten features"},
        "MOM5": {"class": "control", "rationale": "normal-training-only ordinary order-five control"},
        "MOM10": {"class": "control", "rationale": "normal-training-only ordinary order-ten control"},
        "NAIVE": {"class": "control", "rationale": "normal-training-only unweighted signed-power control"},
    }


def _fit(method: str, train: np.ndarray, seed: int, parameters: dict):
    if method == "IsolationForest":
        model = IsolationForest(**parameters, random_state=seed).fit(train)
    elif method == "LocalOutlierFactor":
        model = LocalOutlierFactor(**parameters).fit(train)
    elif method == "OneClassSVM":
        model = OneClassSVM(**parameters).fit(train)
    elif method == "EllipticEnvelope":
        model = EllipticEnvelope(**parameters, random_state=seed).fit(train)
    else:
        raise ValueError(method)
    return model


def _runner(data, seed, config, variants):
    train, test = data["normal_train_features"], data["test_features"]
    out = {}
    for variant in variants:
        fitted_train, fitted_test = BASE["_augment"](train, test, variant)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            model = _fit(config["method"], fitted_train, seed,
                         config["estimator_parameters"])
        warning_messages = [str(item.message) for item in caught]
        # sklearn novelty detectors return larger scores for inliers.
        anomaly_score = -np.asarray(model.score_samples(fitted_test), dtype=np.float64)
        out[variant] = {
            "output": {"anomaly_score": anomaly_score,
                       "normal_training_count": len(train),
                       "warning_messages": warning_messages},
            "mechanism_active": variant != "ORIGINAL",
            "mechanism_inactive_reason": "unchanged named novelty detector" if variant == "ORIGINAL" else None,
        }
    return out


def _scorer(variant, output, evaluator):
    del variant
    labels = evaluator["anomaly_labels"]
    scores = output["anomaly_score"]
    return {
        "roc_auc": float(roc_auc_score(labels, scores)),
        "average_precision": float(average_precision_score(labels, scores)),
        "coverage": float(np.isfinite(scores).mean()),
        "normal_training_count": output["normal_training_count"],
        "warning_count": len(output["warning_messages"]),
        "covariance_full_rank_warning": any(
            "covariance matrix associated to your dataset is not full rank" in message
            for message in output["warning_messages"]
        ),
        "warning_messages": output["warning_messages"],
    }


def _source_sha256() -> str:
    digest = hashlib.sha256()
    for path in (
        Path(__file__).resolve(),
        ROOT / "experiments/run_real_data_protocol_v3.py",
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
        ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    source_sha = _source_sha256()
    records, dataset_specs = [], {}
    for dataset in BASE["DATASETS"]:
        for seed in SEEDS:
            data, evaluator, metadata = _normal_only_split(dataset, seed)
            if dataset not in dataset_specs:
                dataset_specs[dataset] = {
                    key: metadata[key] for key in (
                        "dataset_id", "dataset_source", "dataset_source_url", "dataset_docs",
                        "dataset_shape", "feature_sha256", "source_file_receipts",
                        "preprocessing", "split", "source_train_count", "training_rows_used",
                        "inlier_class", "anomaly_class", "inlier_training_count",
                        "inlier_training_fraction",
                    )
                }
            for algorithm_id, method, reference in METHODS:
                config = {
                    "dataset": dataset, "method": method,
                    "source_train_count": metadata["source_train_count"],
                    "training_rows_used": metadata["training_rows_used"],
                    "inlier_training_count": metadata["inlier_training_count"],
                    "training_subset_indices_sha256": metadata["training_subset_indices_sha256"],
                    "normal_training_features_sha256": metadata["normal_training_features_sha256"],
                    "test_features_sha256": metadata["test_features_sha256"],
                    "scaler_policy": "fit only on normal training rows",
                    "training_protocol": "fit only normal-class subset; labels never reach detector",
                    "score_direction": "higher means more anomalous",
                    "comparison_protocol": "same train-only transform policy and fixed estimator parameters across variants",
                }
                config["estimator_parameters"] = ESTIMATOR_PARAMETERS[method]
                record = run_adapter(
                    experiment_id="normal_only_anomaly_real_data_v1",
                    algorithm_id=f"{dataset.upper()}:{algorithm_id}", method=method,
                    reference_implementation=reference,
                    applicability=_applicability(method), runner=_runner,
                    scorer=_scorer, data=data, evaluator_data=evaluator,
                    seed=seed, configuration=config, source_revision=source_revision,
                    adapter_source_sha256=source_sha,
                )
                record["dataset_id"] = dataset
                record["family"] = "normal_only_anomaly_detection"
                records.append(record)

    payload = {
        "schema": 1,
        "experiment_id": "normal_only_anomaly_real_data_v2",
        "status": "normal_only_real_data_exploratory_pilot_not_confirmatory",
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
            "Train target labels are used only by the predeclared dataset protocol to select the inlier class; the detector receives feature arrays only and is fitted exclusively on non-anomaly training rows.",
            "The held-out evaluator marks the predeclared anomaly class and computes ROC AUC and average precision; the anomaly prevalence is dataset- and split-specific.",
            "No threshold is tuned on the held-out evaluation set; ROC AUC and average precision are threshold-free ranking metrics.",
            "LM5/LM10/MOM5/MOM10/NAIVE features and scaling are fitted only on normal training features, then applied to all test examples.",
            "The earlier real-data protocol v2 anomaly records fit on mixed-class training features; they are retained as contaminated-training anomaly-screening pilots and are not one-class novelty-detection evidence.",
        ],
        "limitations": [
            "Only Wine and Optdigits with three seeds are covered; the anomaly class is a predeclared dataset class, not a naturally occurring anomaly label.",
            "No hyperparameter search, matched false-positive calibration, or confirmatory inference was performed.",
            "Generic higher-order feature augmentation is not a canonical adaptation of these published estimators.",
            "Optdigits uses a target-independent 800-row subset from the official training partition; the normal-only subset is selected from that subset.",
        ],
        "records": records,
    }
    result_path = ROOT / "results/normal_only_anomaly_real_v2/protocol_runs.json"
    manifest_path = ROOT / "docs/evidence/normal-only-anomaly-real-v2/manifest.json"
    if result_path.exists() or manifest_path.exists():
        raise FileExistsError("Versioned normal-only anomaly pilot artifacts already exist")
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
        "logical_run_count": sum(len(record["observations"]) for record in records),
        "variant_observation_count": sum(len(record["observations"]) for record in records),
        "not_applicable_count": sum(o["status"] == "not_applicable"
                                     for r in records for o in r["observations"]),
        "started_unix": started,
    }
    manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
