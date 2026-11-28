#!/usr/bin/env python3
"""Recover causal O-E02/O-E05 prequential metrics from frozen STL-10 inputs.

This evaluation-only replay uses the historical run configurations and exact
cached training feature splits. It does not retrain an encoder or rewrite any
historical result. The output is a new, hash-bound audit artifact.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
from pathlib import Path

import numpy as np

from lmoment_lifelong.cifar10_pretrained import load_cifar10_features
from lmoment_lifelong.cifar10_suite import streaming_discovery
from lmoment_lifelong.metrics import cluster_scores, prequential_cluster_scores


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_COMPARISON = ROOT / "results/stl10_baseline_independent_v1/best_vs_best_comparison.json"
TRACKS = {"O-E02": "E02", "O-E05": "E05"}
METHODS = ("baseline", "lmoment")


def _read(path: Path):
    return json.loads(path.read_text())


def _close(a, b, tol=1e-12):
    return abs(float(a) - float(b)) <= tol


def replay_one(track_id: str, method: str, path: Path) -> dict:
    historical = _read(path)
    cfg = historical["config"]
    if cfg["dataset"] != "stl10" or cfg["track"] != TRACKS[track_id]:
        raise ValueError(f"Unexpected historical config for {track_id}/{method}: {path}")
    cache = ROOT / cfg["feature_cache"]
    (train, train_y), (val, val_y), (test, test_y), split, _meta = load_cifar10_features(
        cache, dataset="stl10", seed=cfg["seed"],
        train_per_class=cfg["samples_per_class"], val_per_class=cfg["val_per_class"],
        test_per_class=cfg["test_per_class"], feature_dim=cfg["feature_dim"],
        whiten=cfg["pca_whiten"], normalize=cfg["l2_normalize"])
    manifest_path = path.parent / "split_manifest.json"
    saved_split = _read(manifest_path)
    split_match = True
    for key in ("train_indices", "val_indices", "validation_indices", "test_indices"):
        if key in split and key in saved_split:
            split_match &= np.array_equal(np.asarray(split[key]), np.asarray(saved_split[key]))
    if not split_match:
        raise ValueError(f"Recreated split differs from frozen manifest: {manifest_path}")
    if len(train) != len(train_y) or len(val) != len(val_y) or len(test) != len(test_y):
        raise ValueError("Feature/label split sizes do not align")

    variant = historical["variants"][method]
    replayed = streaming_discovery(
        train, train_y, method, cfg["seed"], blocked=cfg["track"] == "E05",
        mapping_holdout=(val, val_y),
        threshold=cfg["discovery_radius"], candidate_radius_factor=cfg["candidate_radius_factor"],
        max_classes=cfg["max_discovered_classes"], projections=cfg["statistical_projections"],
        min_support=cfg["min_support"])
    emitted = np.asarray(replayed["prequential_predictions"], dtype=np.int64)
    labels = np.asarray(replayed["prequential_labels"], dtype=np.int64)
    saved_predictions = np.asarray(variant["prequential_predictions"], dtype=np.int64)
    canonical = np.asarray([
        replayed["_checkpoint"].canonical_identity(int(p)) if p >= 0 else -1
        for p in emitted], dtype=np.int64)
    if not np.array_equal(canonical, saved_predictions):
        raise ValueError(f"Final-alias canonical replay does not reproduce frozen sequence: {track_id}/{method}")
    if not np.array_equal(labels, np.asarray(variant["prequential_labels"], dtype=np.int64)):
        raise ValueError(f"Stream labels/order do not match frozen record: {track_id}/{method}")

    corrected = prequential_cluster_scores(labels, emitted)
    historical_scores = cluster_scores(labels, saved_predictions)
    saved_scores = variant["prequential"]
    reproduced = {
        "coverage": _close(historical_scores["coverage"], saved_scores["coverage"]),
        "ari": _close(historical_scores["ari"], saved_scores["ari"]),
        "nmi": _close(historical_scores["nmi"], saved_scores["nmi"]),
        "full_mapped_accuracy": _close(historical_scores["full_mapped_accuracy"],
                                        saved_scores["fixed_mapping_accuracy"]),
    }
    if not all(reproduced.values()):
        raise ValueError(f"Historical post-hoc metrics not reproduced: {track_id}/{method}: {reproduced}")
    return {
        "track": track_id, "method": method,
        "historical_result_path": str(path.relative_to(ROOT)),
        "historical_result_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "historical_source_commit": historical["source_commit"],
        "split_manifest_path": str(manifest_path.relative_to(ROOT)),
        "split_manifest_sha256": hashlib.sha256(manifest_path.read_bytes()).hexdigest(),
        "split_match_verified": True,
        "stream_labels_and_order_match": True,
        "raw_emissions_replay_matches_final_alias_historical_predictions": True,
        "historical_posthoc_metric_reproduction": reproduced,
        "corrected_prequential_metrics": corrected,
        "prequential_partition": "training feature stream; evaluator labels scored online",
        "feature_partition_sizes": {"train": len(train), "validation": len(val), "test": len(test)},
    }


def build_report(comparison_path: Path) -> dict:
    comparison = _read(comparison_path)
    rows = {row["id"]: row for row in comparison["rows"]}
    records = []
    for track_id in TRACKS:
        row = rows[track_id]
        for method, key in (("baseline", "baseline_test_result"),
                            ("lmoment", "lmoment_test_result")):
            records.append(replay_one(track_id, method, ROOT / row[key]))
    return {
        "schema": 1,
        "audit_id": "stl10_prequential_replay_v1",
        "comparison_path": str(comparison_path.relative_to(ROOT)),
        "comparison_sha256": hashlib.sha256(comparison_path.read_bytes()).hexdigest(),
        "audit_source_commit": subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
        "replay_script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "historical_artifacts_modified": False,
        "retraining_performed": False,
        "records": records,
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--comparison", type=Path, default=DEFAULT_COMPARISON)
    parser.add_argument("--output", type=Path,
                        default=ROOT / "docs/evidence/stl10-reporting-v1/prequential_replay.json")
    args = parser.parse_args(argv)
    report = build_report(args.comparison)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
    print(f"replayed {len(report['records'])} streams; historical predictions and metrics reproduced")


if __name__ == "__main__":
    main()
