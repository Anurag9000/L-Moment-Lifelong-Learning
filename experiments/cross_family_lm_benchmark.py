"""Synthetic cross-family LM5/LM10 augmentation pilot.

The unmodified sklearn/Torch estimators are the ORIGINAL reference methods.
LM5/LM10 and MOM5/MOM10 are generic input-feature augmentations fit on the
training partition only; they are not claimed to be canonical adaptations of
the reference algorithms. Change detection uses family-specific window
statistics. Outputs are small, versioned JSON evidence records.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import platform
import sys
import time
from pathlib import Path

import numpy as np
import scipy
import sklearn
from sklearn.cluster import KMeans
from sklearn.datasets import make_blobs, make_moons
from sklearn.decomposition import FastICA, PCA
from sklearn.ensemble import IsolationForest
from sklearn.metrics import (adjusted_rand_score, accuracy_score, roc_auc_score,
                             mean_squared_error)
from sklearn.model_selection import train_test_split
from sklearn.neighbors import LocalOutlierFactor, KernelDensity
from sklearn.neural_network import MLPClassifier

from lmoment_lifelong.statistics import lmoments


VARIANTS = ("ORIGINAL", "LM5", "LM10", "MOM5", "MOM10")

REFERENCE_IMPLEMENTATIONS = {
    "KMeans": "sklearn.cluster.KMeans",
    "PCA": "sklearn.decomposition.PCA",
    "FastICA": "sklearn.decomposition.FastICA",
    "IsolationForest": "sklearn.ensemble.IsolationForest",
    "LocalOutlierFactor": "sklearn.neighbors.LocalOutlierFactor(novelty=True)",
    "window_statistic_shift": "explicit rolling mean/scale reference detector",
    "KernelDensity": "sklearn.neighbors.KernelDensity(kernel='gaussian')",
    "MLPClassifier": "sklearn.neural_network.MLPClassifier",
    "TorchAutoencoder": "fixed PyTorch fully-connected reconstruction network",
}


def _applicability(method, variant):
    if variant == "ORIGINAL":
        return {"class": "reference", "rationale": "unmodified reference implementation"}
    if variant.startswith("MOM"):
        return {"class": "control", "rationale": "ordinary central-moment counterpart to the LM intervention"}
    if method == "KernelDensity":
        return {"class": "wrapper", "rationale": "L-moment shape adjusts the KDE bandwidth; KDE estimator is unchanged"}
    if method == "window_statistic_shift":
        return {"class": "core", "rationale": "L-moment signature is the change score itself"}
    return {"class": "augment", "rationale": "train-fitted L-moment weights define appended input features"}


class MomentAugmenter:
    """Append bounded standardized powers weighted by train-set shape moments."""

    def __init__(self, order: int, conventional: bool = False):
        self.order = order
        self.conventional = conventional

    def fit(self, x):
        x = np.asarray(x, dtype=float)
        self.center_ = np.mean(x, axis=0)
        self.scale_ = np.std(x, axis=0).clip(1e-8)
        z = (x - self.center_) / self.scale_
        if self.conventional:
            weights = [np.mean(z ** r, axis=0) for r in range(3, self.order + 1)]
        else:
            lm = lmoments(x, self.order)
            lscale = np.maximum(np.abs(lm[1]), 1e-8)
            weights = [lm[r - 1] / lscale for r in range(3, self.order + 1)]
        self.weights_ = np.stack(weights)
        # Keep the added coordinates on a stable comparable scale while
        # preserving the relative shape signature across moment orders.
        self.weights_ /= np.maximum(1.0, np.max(np.abs(self.weights_), axis=0, keepdims=True))
        return self

    def transform(self, x):
        x = np.asarray(x, dtype=float)
        z = (x - self.center_) / self.scale_
        added = [self.weights_[i] * np.sign(z) * np.abs(z) ** r
                 for i, r in enumerate(range(3, self.order + 1))]
        return np.concatenate([x, *added], axis=1)


def _variant_data(train, test, variant):
    if variant == "ORIGINAL":
        return train, test
    conventional = variant.startswith("MOM")
    order = int(variant[3:] if conventional else variant[2:])
    adapter = MomentAugmenter(order, conventional).fit(train)
    return adapter.transform(train), adapter.transform(test)


def _cluster(seed):
    x, y = make_blobs(n_samples=800, centers=4, n_features=6, cluster_std=1.5,
                      random_state=seed)
    tr, te, ytr, yte = train_test_split(x, y, test_size=.3, random_state=seed, stratify=y)
    rows = []
    for v in VARIANTS:
        a, b = _variant_data(tr, te, v)
        model = KMeans(n_clusters=4, n_init=10, random_state=seed).fit(a)
        pred = model.predict(b)
        rows.append({"variant": v, "ari": float(adjusted_rand_score(yte, pred)),
                     "coverage": 1.0, "mechanism_active": v != "ORIGINAL"})
    return rows


def _representation(seed, method):
    x, _ = make_blobs(n_samples=600, centers=5, n_features=8, cluster_std=2.0,
                      random_state=seed)
    tr, te = train_test_split(x, test_size=.25, random_state=seed)
    rows = []
    for v in VARIANTS:
        a, b = _variant_data(tr, te, v)
        if method == "PCA":
            model = PCA(n_components=4, random_state=seed).fit(a)
            estimate = model.inverse_transform(model.transform(b))[:, :x.shape[1]]
        else:
            model = FastICA(n_components=4, whiten="unit-variance", max_iter=1000,
                            tol=1e-3, random_state=seed).fit(a)
            estimate = model.inverse_transform(model.transform(b))[:, :x.shape[1]]
        rows.append({"variant": v, "reconstruction_mse": float(mean_squared_error(te, estimate)),
                     "mechanism_active": v != "ORIGINAL"})
    return rows


def _anomaly(seed, method):
    rng = np.random.default_rng(seed)
    normal = rng.normal(size=(700, 6))
    outlier = rng.uniform(-5, 5, size=(100, 6))
    x = np.vstack([normal, outlier])
    y = np.r_[np.zeros(len(normal)), np.ones(len(outlier))]
    idx = rng.permutation(len(x))
    split = int(.65 * len(x))
    tr, te, ytr, yte = x[idx[:split]], x[idx[split:]], y[idx[:split]], y[idx[split:]]
    rows = []
    for v in VARIANTS:
        a, b = _variant_data(tr, te, v)
        if method == "IsolationForest":
            model = IsolationForest(n_estimators=120, contamination="auto", random_state=seed).fit(a)
            score = -model.score_samples(b)
        else:
            model = LocalOutlierFactor(n_neighbors=25, novelty=True, contamination="auto").fit(a)
            score = -model.score_samples(b)
        rows.append({"variant": v, "roc_auc": float(roc_auc_score(yte, score)),
                     "mechanism_active": v != "ORIGINAL"})
    return rows


def _change(seed):
    rng = np.random.default_rng(seed)
    n, width, shift = 640, 64, 320
    seq = rng.normal(size=n)
    seq[shift:] += .85
    # The first stable windows calibrate each threshold; later stable windows
    # are reserved for a held-out false-alarm estimate.
    scores = {v: [] for v in ("ORIGINAL", "LM5", "LM10", "MOM5", "MOM10")}
    ends = []
    for end in range(width, n + 1, 8):
        ref = seq[max(0, end - 2 * width):end - width]
        cur = seq[end - width:end]
        if len(ref) < width:
            continue
        ends.append(end)
        scores["ORIGINAL"].append(abs(float(np.mean(cur) - np.mean(ref))) /
                                  (float(np.std(ref)) + 1e-8))
        for v in VARIANTS[1:]:
            order = int(v[-1:]) if v[-1:] in "5" else 10
            if v.startswith("MOM"):
                zr = (ref - np.mean(ref)) / (np.std(ref) + 1e-8)
                zc = (cur - np.mean(ref)) / (np.std(ref) + 1e-8)
                mr = np.array([np.mean(zr ** r) for r in range(1, order + 1)])
                mc = np.array([np.mean(zc ** r) for r in range(1, order + 1)])
            else:
                mr = lmoments(ref, order).ravel()
                mc = lmoments(cur, order).ravel()
            scores[v].append(float(np.linalg.norm(mc - mr) / (np.linalg.norm(mr) + 1e-8)))
    # Construct separate calibration scores from windows ending before shift.
    rows = []
    for v, vals in scores.items():
        paired = [(end, value) for end, value in zip(ends, vals) if end <= shift]
        cut = max(1, int(.65 * len(paired)))
        calibration, stable_eval = paired[:cut], paired[cut:]
        threshold = float(max((s for _, s in calibration), default=float("inf")))
        post = [(end, value) for end, value in zip(ends, vals) if end > shift]
        alarm = next((end for end, value in post if value > threshold), None)
        false_alarms = sum(s > threshold for _, s in stable_eval)
        rows.append({"variant": v, "calibration_windows": len(calibration),
                     "stable_evaluation_windows": len(stable_eval),
                     "stable_false_alarms": int(false_alarms),
                     "stable_false_alarm_rate": (float(false_alarms / len(stable_eval))
                                                 if stable_eval else None),
                     "threshold": threshold,
                     "detection_delay": None if alarm is None else int(max(0, alarm - shift)),
                     "mechanism_active": v != "ORIGINAL"})
    return rows


def _density(seed, variant):
    rng = np.random.default_rng(seed)
    x = np.r_[rng.normal(-1.2, .45, 500), rng.normal(1.0, .7, 500)][:, None]
    rng.shuffle(x)
    tr, te = x[:700], x[700:]
    scale = float(np.std(tr))
    if variant == "ORIGINAL":
        bw = .35 * scale
    elif variant.startswith("LM"):
        order = int(variant[2:])
        lm = lmoments(tr, order).ravel()
        # L2 sets scale; the aggregate higher-order L-shape controls a bounded
        # multiplicative bandwidth adjustment.
        shape = np.linalg.norm(lm[2:]) / (abs(lm[1]) + 1e-8)
        bw = .35 * abs(lm[1]) * np.clip(1 + shape, .5, 2.0)
    else:
        order = int(variant[3:])
        z = (tr - np.mean(tr)) / (scale + 1e-8)
        shape = np.linalg.norm([np.mean(z ** r) for r in range(3, order + 1)])
        bw = .35 * scale * np.clip(1 + shape, .5, 2.0)
    model = KernelDensity(kernel="gaussian", bandwidth=max(float(bw), 1e-3)).fit(tr)
    return {"variant": variant, "heldout_log_density": float(model.score(te) / len(te)),
            "bandwidth": float(bw), "mechanism_active": variant != "ORIGINAL"}


def _deep(seed, method):
    x, y = make_moons(n_samples=900, noise=.18, random_state=seed)
    tr, te, ytr, yte = train_test_split(x, y, test_size=.3, random_state=seed, stratify=y)
    rows = []
    for v in VARIANTS:
        a, b = _variant_data(tr, te, v)
        model = MLPClassifier(hidden_layer_sizes=(32, 16), activation="relu", solver="adam",
                              alpha=1e-3, batch_size=64, learning_rate_init=.005,
                              max_iter=250, early_stopping=True, n_iter_no_change=15,
                              random_state=seed)
        model.fit(a, ytr)
        rows.append({"variant": v, "accuracy": float(accuracy_score(yte, model.predict(b))),
                     "iterations": int(model.n_iter_), "mechanism_active": v != "ORIGINAL"})
    return rows


def _autoencoder(seed):
    import torch
    from torch import nn
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    x, _ = make_moons(n_samples=600, noise=.16, random_state=seed)
    tr, te = train_test_split(x, test_size=.25, random_state=seed)
    rows = []
    for v in VARIANTS:
        a, b = _variant_data(tr, te, v)
        mean, scale = a.mean(axis=0), a.std(axis=0).clip(1e-6)
        a = (a - mean) / scale
        b = (b - mean) / scale
        model = nn.Sequential(nn.Linear(a.shape[1], 24), nn.ReLU(), nn.Linear(24, 6),
                              nn.ReLU(), nn.Linear(6, 24), nn.ReLU(),
                              nn.Linear(24, a.shape[1]))
        optimizer = torch.optim.Adam(model.parameters(), lr=2e-3)
        tx = torch.as_tensor(a, dtype=torch.float32)
        model.train()
        for _ in range(40):
            order = rng.permutation(len(tx))
            for start in range(0, len(order), 64):
                batch = tx[order[start:start + 64]]
                optimizer.zero_grad()
                loss = torch.mean((model(batch) - batch) ** 2)
                loss.backward()
                optimizer.step()
        model.eval()
        with torch.no_grad():
            pred = model(torch.as_tensor(b, dtype=torch.float32)).numpy()
        original_dims = x.shape[1]
        rows.append({"variant": v, "reconstruction_mse": float(mean_squared_error(
                         b[:, :original_dims], pred[:, :original_dims])),
                     "epochs": 40, "mechanism_active": v != "ORIGINAL"})
    return rows


def run(seeds):
    records = []
    families = [
        ("classical_clustering", "KMeans", _cluster,
         {"data": "make_blobs(n=800, centers=4, dimensions=6, cluster_std=1.5)",
          "split": "70/30 stratified", "n_clusters": 4, "n_init": 10}),
        ("representation", "PCA", lambda s: _representation(s, "PCA"),
         {"data": "make_blobs(n=600, centers=5, dimensions=8, cluster_std=2.0)",
          "split": "75/25", "n_components": 4}),
        ("representation", "FastICA", lambda s: _representation(s, "FastICA"),
         {"data": "make_blobs(n=600, centers=5, dimensions=8, cluster_std=2.0)",
          "split": "75/25", "n_components": 4, "max_iter": 1000,
          "tol": 0.001, "whiten": "unit-variance"}),
        ("anomaly_detection", "IsolationForest", lambda s: _anomaly(s, "IsolationForest"),
         {"data": "700 N(0,I) inliers + 100 uniform[-5,5]^6 outliers",
          "split": "65/35", "n_estimators": 120, "contamination": "auto"}),
        ("anomaly_detection", "LocalOutlierFactor", lambda s: _anomaly(s, "LocalOutlierFactor"),
         {"data": "700 N(0,I) inliers + 100 uniform[-5,5]^6 outliers",
          "split": "65/35", "n_neighbors": 25, "novelty": True}),
        ("change_detection", "window_statistic_shift", _change,
         {"data": "N=640 Gaussian series; +0.85 mean shift at 320",
          "reference_window": 64, "current_window": 64, "step": 8,
          "calibration_fraction": 0.65, "threshold": "max calibration score"}),
        ("density_estimation", "KernelDensity", None,
         {"data": "500 N(-1.2,0.45^2) + 500 N(1.0,0.7^2)",
          "split": "700/300", "kernel": "gaussian", "base_bandwidth": "0.35 * train std"}),
        ("small_deep_learning", "MLPClassifier", lambda s: _deep(s, "MLPClassifier"),
         {"data": "make_moons(n=900, noise=0.18)", "split": "70/30 stratified",
          "hidden_layers": [32, 16], "activation": "relu", "solver": "adam",
          "alpha": 0.001, "batch_size": 64, "learning_rate": 0.005,
          "max_iter": 250, "early_stopping": True}),
        ("small_deep_learning", "TorchAutoencoder", _autoencoder,
         {"data": "make_moons(n=600, noise=0.16)", "split": "75/25",
          "layers": ["input", 24, 6, 24, "input"], "activation": "relu",
          "optimizer": "Adam", "learning_rate": 0.002, "epochs": 40}),
    ]
    for seed in seeds:
        for family, method, runner, method_config in families:
            start = time.monotonic()
            result = ([_density(seed, v) for v in VARIANTS] if runner is None else runner(seed))
            config = {"seed": seed, "family": family, "method": method,
                      "method_config": method_config, "variants": list(VARIANTS),
                      "moment_augmentation": "append sign(z)*abs(z)^r * train-set moment-ratio weights",
                      "comparability": "matched method hyperparameters; representation/statistic change is intervention"}
            records.append({"family": family, "method": method, "seed": seed,
                            "metrics": result, "elapsed_seconds": time.monotonic() - start,
                            "reference_implementation": REFERENCE_IMPLEMENTATIONS[method],
                            "reference_fidelity": "ORIGINAL branch instantiates the named reference with its declared fixed configuration",
                            "variant_applicability": {v: _applicability(method, v) for v in VARIANTS},
                            "config": config,
                            "configuration_hash": hashlib.sha256(json.dumps(
                                config, sort_keys=True, separators=(",", ":")).encode()).hexdigest(),
                            "configuration_comparable": True,
                            "expected_configuration_differences": ["input representation or statistic by variant"],
                            "applicability": "augment" if method != "window_statistic_shift" else "core+control"})
    return records


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    parser.add_argument("--output", default="results/cross_family_lm_v1/pilot.json")
    args = parser.parse_args(argv)
    if not args.seeds or min(args.seeds) < 0:
        parser.error("seeds must be non-negative")
    started = time.time()
    result = run(args.seeds)
    source = Path(__file__).read_bytes()
    payload = {
        "schema": 1, "experiment_id": "cross_family_lm_synthetic_v1",
        "status": "synthetic_pilot_not_confirmatory",
        "source_sha256": hashlib.sha256(source).hexdigest(),
        "git_commit": __import__("subprocess").check_output(
            ["git", "rev-parse", "HEAD"], text=True).strip(),
        "python": sys.version, "platform": platform.platform(), "numpy": np.__version__,
        "scipy": scipy.__version__, "scikit_learn": sklearn.__version__,
        "torch": importlib.metadata.version("torch"), "seeds": args.seeds,
        "variants": list(VARIANTS),
        "limitations": [
            "synthetic generated datasets only; no external benchmark datasets",
            "moment variants are generic train-fitted feature augmentations, not canonical algorithms",
            "MOM high-order powers are unstable controls and are not expected to be robust",
            "single fixed configs and few seeds; no hyperparameter search or confirmatory inference",
            "PCA/FastICA/MLP use sklearn references; autoencoder is a small custom PyTorch reference",
        ],
        "records": result, "started_unix": started,
    }
    dest = Path(args.output)
    dest.parent.mkdir(parents=True, exist_ok=True)
    temp = dest.with_suffix(dest.suffix + ".tmp")
    temp.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    temp.replace(dest)
    print(f"wrote {len(result)} family-seed records to {dest}")


if __name__ == "__main__":
    main()
