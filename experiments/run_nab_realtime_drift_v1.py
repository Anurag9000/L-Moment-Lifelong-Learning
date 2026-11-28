"""Evaluate causal LM and moment score streams on pinned NAB real series.

River Page-Hinkley and ADWIN are unchanged. Each receives one scalar score per
non-overlapping data block; a label-free normal prefix calibrates its setting.
NAB event windows are held only by the evaluator and define event hit/delay and
false-alarm counts. This is real-world anomaly-window evaluation, not a claim
that the labels are verified change points.
"""
from __future__ import annotations

import csv
import hashlib
import importlib.metadata
import itertools
import json
import os
import platform
import subprocess
import sys
import time
import urllib.request
from datetime import datetime
from pathlib import Path

import numpy as np
from river.drift import ADWIN, PageHinkley

from lmoment_lifelong.benchmark_protocol import content_hash, run_adapter
from lmoment_lifelong.statistics import lmoments

ROOT = Path(__file__).resolve().parents[1]
NAB_COMMIT = "ea702d75cc2258d9d7dd35ca8e5e2539d71f3140"
NAB_BASE_URL = f"https://raw.githubusercontent.com/Numenta/NAB/{NAB_COMMIT}/"
CACHE = Path.home() / ".cache/lmoment_lifelong_learning/datasets/nab" / NAB_COMMIT
REFERENCE_SIZE = 256
BLOCK_SIZE = 24
CALIBRATION_FRACTION = 0.60
MAX_CALIBRATION_ALARMS = 1
VARIANTS = ("ORIGINAL", "LM5", "LM10", "MOM5", "MOM10", "NAIVE")
METHODS = (
    ("CD-02", "PageHinkley", "river.drift.PageHinkley"),
    ("CD-03", "ADWIN", "river.drift.ADWIN"),
)
DATASETS = {
    "machine_temperature_system_failure": {
        "relative_path": "data/realKnownCause/machine_temperature_system_failure.csv",
        "anomaly_path": "realKnownCause/machine_temperature_system_failure.csv",
        "dataset_url": "https://github.com/Numenta/NAB/blob/ea702d75cc2258d9d7dd35ca8e5e2539d71f3140/data/realKnownCause/machine_temperature_system_failure.csv",
        "anomaly_class": "system failure and related abnormal temperature intervals",
        "data_sha256": "92bf5b87fc7f9bba8ca0b7ec63ccaac8cb4a1371a258e8c29a10ae9c018d82a4",
        "rows": 22695,
    },
    "ambient_temperature_system_failure": {
        "relative_path": "data/realKnownCause/ambient_temperature_system_failure.csv",
        "anomaly_path": "realKnownCause/ambient_temperature_system_failure.csv",
        "dataset_url": "https://github.com/Numenta/NAB/blob/ea702d75cc2258d9d7dd35ca8e5e2539d71f3140/data/realKnownCause/ambient_temperature_system_failure.csv",
        "anomaly_class": "ambient temperature anomaly intervals",
        "data_sha256": "230b68ccca20f59d562afd5d24ad52939c9b784386bed0054018358bf9120581",
        "rows": 7267,
    },
}
LABEL_FILES = {
    "combined_labels.json": {
        "sha256": "98724014c162fcfd4be605683517f194051a54e98756c53667bd33ddbc644d9b",
        "relative_path": "labels/combined_labels.json",
    },
    "combined_windows.json": {
        "sha256": "1e1fbc4601321aad8d0f8b3784c8134299379f68f6c1f7777565f8ffd57ab6b1",
        "relative_path": "labels/combined_windows.json",
    },
}


def _fetch_verified(relative_path: str, destination: Path, expected_sha256: str) -> dict:
    destination.parent.mkdir(parents=True, exist_ok=True)
    if not destination.exists():
        temporary = destination.with_suffix(destination.suffix + ".download")
        with urllib.request.urlopen(NAB_BASE_URL + relative_path, timeout=60) as response:
            temporary.write_bytes(response.read())
        temporary.replace(destination)
    raw = destination.read_bytes()
    digest = hashlib.sha256(raw).hexdigest()
    if digest != expected_sha256:
        raise ValueError(f"NAB checksum mismatch for {relative_path}: {digest}")
    return {"relative_path": relative_path, "url": NAB_BASE_URL + relative_path,
            "bytes": len(raw), "sha256": digest}


def _timestamp(value: str) -> datetime:
    return datetime.fromisoformat(value)


def _load_csv(path: Path) -> tuple[list[str], np.ndarray]:
    timestamps, values = [], []
    with path.open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames != ["timestamp", "value"]:
            raise ValueError(f"Unexpected NAB columns in {path}: {reader.fieldnames}")
        for row in reader:
            timestamps.append(row["timestamp"])
            values.append(float(row["value"]))
    values = np.asarray(values, dtype=np.float64)
    if len(values) != len(timestamps) or not np.isfinite(values).all():
        raise ValueError(f"Invalid values in {path}")
    return timestamps, values


def _dataset(dataset_id: str, combined_labels: dict, combined_windows: dict):
    spec = DATASETS[dataset_id]
    data_receipt = _fetch_verified(
        spec["relative_path"], CACHE / Path(spec["relative_path"]).name,
        spec["data_sha256"],
    )
    label_receipts = {
        name: _fetch_verified(entry["relative_path"], CACHE / name, entry["sha256"])
        for name, entry in LABEL_FILES.items()
    }
    timestamps, values = _load_csv(CACHE / Path(spec["relative_path"]).name)
    if len(values) != spec["rows"]:
        raise ValueError(f"Unexpected row count for {dataset_id}: {len(values)}")
    key = spec["anomaly_path"]
    anomaly_points = combined_labels.get(key)
    windows = combined_windows.get(key)
    if not anomaly_points or not windows or len(anomaly_points) != len(windows):
        raise ValueError(f"NAB annotation mismatch for {key}")
    event_windows = []
    first_event_index = len(values)
    for point, pair in zip(anomaly_points, windows):
        start, end = map(_timestamp, pair)
        point_time = _timestamp(point)
        if not start <= point_time <= end or end < start:
            raise ValueError(f"Anomaly point outside combined window in {key}")
        start_index = next((index for index, timestamp in enumerate(timestamps)
                            if _timestamp(timestamp) >= start), len(timestamps))
        first_event_index = min(first_event_index, start_index)
        event_windows.append({"start": start.isoformat(), "end": end.isoformat(),
                              "label_timestamp": point_time.isoformat()})
    complete_blocks = (len(values) - REFERENCE_SIZE) // BLOCK_SIZE
    if complete_blocks < 3:
        raise ValueError(f"Series too short for the declared protocol: {dataset_id}")
    reference = values[:REFERENCE_SIZE]
    full_blocks = values[REFERENCE_SIZE:REFERENCE_SIZE + complete_blocks * BLOCK_SIZE].reshape(
        complete_blocks, BLOCK_SIZE)
    pre_event_blocks = (first_event_index - REFERENCE_SIZE) // BLOCK_SIZE
    calibration_end = int(pre_event_blocks * CALIBRATION_FRACTION)
    if calibration_end < 8 or calibration_end >= complete_blocks:
        raise ValueError(f"Insufficient normal calibration prefix for {dataset_id}")
    block_end_indices = (REFERENCE_SIZE + (np.arange(complete_blocks) + 1) * BLOCK_SIZE - 1)
    block_end_timestamps = [timestamps[int(index)] for index in block_end_indices]
    data = {
        "reference": reference,
        "calibration_blocks": full_blocks[:calibration_end],
        "evaluation_blocks": full_blocks[calibration_end:],
    }
    evaluator = {
        "evaluation_timestamps": block_end_timestamps[calibration_end:],
        "event_windows": event_windows,
        "anomaly_points": anomaly_points,
    }
    deltas = [(_timestamp(right) - _timestamp(left)).total_seconds()
              for left, right in itertools.pairwise(timestamps)]
    non_monotonic_indices = [index + 1 for index, delta in enumerate(deltas)
                             if delta <= 0]
    positive_deltas = [delta for delta in deltas if delta > 0]
    metadata = {
        "dataset_id": dataset_id,
        "dataset_source": "Numenta Anomaly Benchmark realKnownCause series, pinned to repository commit " + NAB_COMMIT,
        "dataset_source_url": spec["dataset_url"],
        "dataset_docs": "https://github.com/Numenta/NAB#corpus",
        "dataset_shape": [len(values), 1],
        "feature_sha256": content_hash({"timestamps": timestamps, "values": values}),
        "source_file_receipts": {"data": data_receipt, **label_receipts},
        "preprocessing": "none; original scalar values retained",
        "split": (f"frozen reference={REFERENCE_SIZE} rows; non-overlapping blocks={BLOCK_SIZE}; "
                  f"first {calibration_end} post-reference blocks are calibration, "
                  "remaining chronological blocks are evaluation"),
        "sampling_seconds_min": min(positive_deltas),
        "sampling_seconds_max": max(positive_deltas),
        "non_monotonic_timestamp_step_count": len(non_monotonic_indices),
        "non_monotonic_timestamp_row_indices": non_monotonic_indices,
        "event_count": len(event_windows),
        "event_windows": event_windows,
        "anomaly_points": anomaly_points,
        "calibration_end_block_index": calibration_end,
        "normal_calibration_blocks": calibration_end,
        "first_event_block_index": pre_event_blocks,
        "discarded_incomplete_tail_rows": int(len(values) - REFERENCE_SIZE - complete_blocks * BLOCK_SIZE),
        "annotation_semantics": "NAB combined labels and combined anomaly windows; these indicate annotated anomalies, not guaranteed change points",
    }
    return data, evaluator, metadata


def _score_series(reference: np.ndarray, blocks: np.ndarray, variant: str) -> np.ndarray:
    ref = np.asarray(reference, dtype=np.float64).reshape(-1)
    blocks = np.asarray(blocks, dtype=np.float64)
    if blocks.ndim != 2 or blocks.shape[1] < 10 or len(ref) < 10:
        raise ValueError("Reference and blocks require at least ten values")
    if not np.isfinite(ref).all() or not np.isfinite(blocks).all():
        raise ValueError("NAB time series blocks must be finite")
    if variant == "ORIGINAL":
        scale = max(float(np.std(ref, ddof=1)), 1e-8)
        return np.asarray([
            abs(float(np.mean(block) - np.mean(ref))) /
            (scale * np.sqrt(1 / len(ref) + 1 / len(block)))
            for block in blocks
        ])
    if variant in ("LM5", "LM10"):
        order = 10 if variant == "LM10" else 5
        baseline = lmoments(ref, order)
        scale = max(abs(float(baseline[1, 0])), 1e-8)
        return np.asarray([
            np.linalg.norm((lmoments(block, order)[:, 0] - baseline[:, 0]) / scale)
            for block in blocks
        ])
    if variant in ("MOM5", "MOM10"):
        order = 10 if variant == "MOM10" else 5
        center = float(np.mean(ref))
        scale = max(float(np.std(ref, ddof=1)), 1e-8)
        base = (ref - center) / scale
        baseline = np.asarray([np.mean(base ** power) for power in range(1, order + 1)])
        return np.asarray([
            np.linalg.norm(np.asarray([
                np.mean(((block - center) / scale) ** power)
                for power in range(1, order + 1)
            ]) - baseline)
            for block in blocks
        ])
    if variant == "NAIVE":
        quantiles = (0.1, 0.5, 0.9)
        scale = max(float(np.std(ref, ddof=1)), 1e-8)
        baseline = np.quantile(ref, quantiles)
        return np.asarray([
            np.linalg.norm((np.quantile(block, quantiles) - baseline) / scale)
            for block in blocks
        ])
    raise ValueError(variant)


def _detector(method: str, parameter: float):
    if method == "PageHinkley":
        return PageHinkley(min_instances=8, delta=0.005, threshold=float(parameter),
                           alpha=0.9999, mode="up")
    if method == "ADWIN":
        return ADWIN(delta=float(parameter), clock=1, max_buckets=5,
                     min_window_length=5, grace_period=8)
    raise ValueError(method)


def _alarms(method: str, scores: np.ndarray, parameter: float) -> np.ndarray:
    detector = _detector(method, parameter)
    alarms = []
    for value in scores:
        detector.update(float(value))
        alarms.append(bool(detector.drift_detected))
    return np.asarray(alarms, dtype=bool)


def _calibrate(method: str, calibration_scores: np.ndarray) -> dict:
    if method == "PageHinkley":
        # High-order ordinary-moment controls can have much larger raw scales.
        # Keep one declared finite grid broad enough for every score family.
        candidates = [0.5, 1.0, 2.0, 3.0, 5.0, 8.0, 12.0, 20.0, 40.0,
                      80.0, 160.0, 320.0, 640.0, 1280.0, 2560.0,
                      5120.0, 10240.0, 20480.0, 40960.0, 81920.0,
                      163840.0, 327680.0, 655360.0, 1_000_000.0,
                      10_000_000.0, 100_000_000.0, 1_000_000_000.0]
        more_sensitive = lambda value: -value
    elif method == "ADWIN":
        candidates = [0.001, 0.002, 0.005, 0.01, 0.02, 0.05, 0.1]
        more_sensitive = lambda value: -value
    else:
        raise ValueError(method)
    trials = []
    for candidate in candidates:
        alarm_count = int(_alarms(method, calibration_scores, candidate).sum())
        trials.append({"parameter": candidate, "calibration_alarms": alarm_count})
    feasible = [item for item in trials if item["calibration_alarms"] <= MAX_CALIBRATION_ALARMS]
    selected = max(feasible, key=lambda item: (item["calibration_alarms"],
                                                more_sensitive(item["parameter"])))
    return {
        "parameter_name": "threshold" if method == "PageHinkley" else "delta",
        "selected_parameter": selected["parameter"],
        "selected_calibration_alarms": selected["calibration_alarms"],
        "max_allowed_calibration_alarms": MAX_CALIBRATION_ALARMS,
        "calibration_block_count": len(calibration_scores),
        "candidate_results": trials,
    }


def _applicability(method: str) -> dict:
    result = {}
    for variant in VARIANTS:
        if variant == "ORIGINAL":
            cls, reason = "reference", f"unchanged River {method} on causal mean discrepancy scores"
        elif variant.startswith("LM"):
            cls, reason = "core", "causal block L-moment discrepancy supplies the detector score"
        elif variant.startswith("MOM"):
            cls, reason = "control", "ordinary central-moment block discrepancy control"
        else:
            cls, reason = "control", "fixed quantile block discrepancy control"
        result[variant] = {"class": cls, "rationale": reason}
    return result


def _runner(method: str):
    def run(data, seed, configuration, variants):
        del seed
        reference = data["reference"]
        calibration_blocks = data["calibration_blocks"]
        evaluation_blocks = data["evaluation_blocks"]
        result = {}
        for variant in variants:
            calibration_scores = _score_series(reference, calibration_blocks, variant)
            evaluation_scores = _score_series(reference, evaluation_blocks, variant)
            calibration = _calibrate(method, calibration_scores)
            alarms = _alarms(method, evaluation_scores, calibration["selected_parameter"])
            result[variant] = {
                "output": {
                    "score_series": evaluation_scores,
                    "alarm_series": alarms,
                    "calibration": calibration,
                },
                "mechanism_active": variant != "ORIGINAL",
                "mechanism_inactive_reason": "unchanged River detector with mean discrepancy score" if variant == "ORIGINAL" else None,
            }
        return result
    return run


def _scorer(variant, output, evaluator):
    del variant
    alarms = np.asarray(output["alarm_series"], dtype=bool)
    timestamps = [_timestamp(value) for value in evaluator["evaluation_timestamps"]]
    if len(alarms) != len(timestamps):
        raise ValueError("Alarm stream and evaluator timestamps do not align")
    windows = [(_timestamp(event["start"]), _timestamp(event["end"]),
                _timestamp(event["label_timestamp"])) for event in evaluator["event_windows"]]
    detected = []
    for start, end, point in windows:
        indices = [i for i, (alarm, timestamp) in enumerate(zip(alarms, timestamps))
                   if alarm and start <= timestamp <= end]
        if indices:
            first = timestamps[indices[0]]
            detected.append({"window_start": start.isoformat(),
                             "label_timestamp": point.isoformat(),
                             "first_alarm": first.isoformat(),
                             "delay_from_window_start_minutes": (first - start).total_seconds() / 60,
                             "offset_from_label_minutes": (first - point).total_seconds() / 60})
    in_window = np.asarray([
        any(start <= timestamp <= end for start, end, _point in windows)
        for timestamp in timestamps
    ], dtype=bool)
    false_alarm_indices = np.flatnonzero(alarms & ~in_window)
    calibration = output["calibration"]
    return {
        "event_count": len(windows),
        "detected_event_count": len(detected),
        "event_recall": float(len(detected) / len(windows)) if windows else 0.0,
        "event_detection_details": detected,
        "mean_delay_from_window_start_minutes": float(np.mean([
            row["delay_from_window_start_minutes"] for row in detected
        ])) if detected else None,
        "median_delay_from_window_start_minutes": float(np.median([
            row["delay_from_window_start_minutes"] for row in detected
        ])) if detected else None,
        "mean_offset_from_label_minutes": float(np.mean([
            row["offset_from_label_minutes"] for row in detected
        ])) if detected else None,
        "false_alarm_count": len(false_alarm_indices),
        "false_alarms_per_1000_evaluation_blocks": float(
            len(false_alarm_indices) * 1000 / max(len(alarms), 1)),
        "alarm_count": int(alarms.sum()),
        "evaluation_block_count": len(alarms),
        "coverage": float(len(alarms) / max(len(timestamps), 1)),
        "prequential_status": "not_applicable_alarm_detection_without_predictive_labels",
        "calibration_parameter_name": calibration["parameter_name"],
        "calibration_selected_parameter": calibration["selected_parameter"],
        "calibration_false_alarms": calibration["selected_calibration_alarms"],
        "calibration_false_alarm_rate": float(
            calibration["selected_calibration_alarms"] / calibration["calibration_block_count"]),
        "calibration_block_count": calibration["calibration_block_count"],
        "threshold_calibration_comparable": True,
    }


def _source_sha256() -> str:
    digest = hashlib.sha256()
    for path in (Path(__file__).resolve(), ROOT / "src/lmoment_lifelong/benchmark_protocol.py",
                 ROOT / "src/lmoment_lifelong/statistics.py"):
        digest.update(str(path.relative_to(ROOT)).encode())
        digest.update(b"\0")
        digest.update(path.read_bytes())
    return digest.hexdigest()


def main():
    if importlib.metadata.version("river") != "0.27.0":
        raise RuntimeError("This adapter is pinned to river==0.27.0")
    started = time.time()
    source_revision = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT,
                                               text=True).strip()
    source_sha = _source_sha256()
    labels_path = CACHE / "combined_labels.json"
    windows_path = CACHE / "combined_windows.json"
    label_receipt = _fetch_verified(LABEL_FILES["combined_labels.json"]["relative_path"],
                                    labels_path, LABEL_FILES["combined_labels.json"]["sha256"])
    window_receipt = _fetch_verified(LABEL_FILES["combined_windows.json"]["relative_path"],
                                     windows_path, LABEL_FILES["combined_windows.json"]["sha256"])
    combined_labels = json.loads(labels_path.read_text())
    combined_windows = json.loads(windows_path.read_text())
    records, dataset_specs = [], {}
    for dataset_id in tuple(DATASETS):
        data, evaluator, metadata = _dataset(dataset_id, combined_labels, combined_windows)
        dataset_specs[dataset_id] = metadata
        for algorithm_id, method, reference_name in METHODS:
            configuration = {
                "dataset": dataset_id,
                "river_version": "0.27.0",
                "score_protocol": "non-overlapping chronological block discrepancy against frozen initial reference",
                "reference_rows": REFERENCE_SIZE,
                "block_rows": BLOCK_SIZE,
                "calibration_fraction_of_pre_event_blocks": CALIBRATION_FRACTION,
                "calibration_alarm_budget": MAX_CALIBRATION_ALARMS,
                "threshold_grid": ([0.5, 1.0, 2.0, 3.0, 5.0, 8.0, 12.0, 20.0,
                                    40.0, 80.0, 160.0, 320.0, 640.0, 1280.0,
                                    2560.0, 5120.0, 10240.0, 20480.0, 40960.0,
                                    81920.0, 163840.0, 327680.0, 655360.0,
                                    1_000_000.0, 10_000_000.0, 100_000_000.0,
                                    1_000_000_000.0] if method == "PageHinkley" else
                                   [0.001, 0.002, 0.005, 0.01, 0.02, 0.05, 0.1]),
                "score_family": "ORIGINAL mean, LM5/LM10, MOM5/MOM10, NAIVE quantiles",
            }
            record = run_adapter(
                experiment_id="nab_real_series_change_detection_v1",
                algorithm_id=f"NAB:{algorithm_id}", method=method,
                reference_implementation=reference_name,
                applicability=_applicability(method), runner=_runner(method),
                scorer=_scorer, data=data, evaluator_data=evaluator,
                seed=0, configuration=configuration, source_revision=source_revision,
                adapter_source_sha256=source_sha,
            )
            record["dataset_id"] = dataset_id
            record["family"] = "real_time_series_anomaly_window_detection"
            records.append(record)

    payload = {
        "schema": 1,
        "experiment_id": "nab_real_series_change_detection_v1",
        "status": "pinned_real_series_exploratory_anomaly_window_pilot_not_confirmatory",
        "source_revision": source_revision,
        "adapter_source_sha256": source_sha,
        "python": sys.version,
        "platform": platform.platform(),
        "execution_resources": {"device": "CPU", "gpu_used": False,
                                 "logical_cpu_count": os.cpu_count()},
        "numpy": np.__version__,
        "river": importlib.metadata.version("river"),
        "seeds": [0],
        "variants": list(VARIANTS),
        "methods": [{"algorithm_id": i, "method": m, "reference": r}
                    for i, m, r in METHODS],
        "datasets": dataset_specs,
        "annotation_source_receipts": {"combined_labels": label_receipt,
                                        "combined_windows": window_receipt},
        "interpretation_notes": [
            "The official NAB combined anomaly windows are evaluator-only. NAB labels are anomalous periods, not guaranteed change-point annotations.",
            "Each detector sees a chronological stream of scalar block-discrepancy scores. The River detector implementation is unchanged; LM5/LM10 replace only the score function.",
            "The first 256 raw values form a frozen reference. A 60% prefix of the pre-first-event score blocks calibrates each variant/method parameter; evaluation starts after that prefix, with the detector reset.",
            "Each calibration chooses the most sensitive feasible value on a fixed candidate grid with no more than one calibration alarm. The Page-Hinkley grid extends to 1e9 to accommodate the raw scale of high-order moment controls. No labeled evaluation outcomes tune the threshold.",
            "Event recall, delay from NAB window start, offset from the annotated point, false alarms per 1000 evaluation blocks, and calibration false alarms are reported. No predictive task utility is measured.",
            "The pipeline is deterministic; the single seed field is an ID required by the run ledger, not a random-seed replication.",
        ],
        "limitations": [
            "Only two NAB realKnownCause series and six annotated events are included; series remain narrow and domain-specific.",
            "NAB anomaly windows may represent unusual behavior rather than distribution change; this is not a causal process-change ground truth.",
            "The machine-temperature source has one out-of-order timestamp; source row order is preserved for causal processing and the timestamp irregularity is recorded.",
            "One chronological calibration/evaluation split per series; no independent temporal fold or stochastic seed replication.",
            "Threshold calibration has a finite candidate grid and an allowance of one false alarm; equal calibration false-alarm rates are not guaranteed.",
            "High-order block L-moments are noisy at block size 24; results do not establish LM10 superiority.",
        ],
        "records": records,
    }
    result_path = ROOT / "results/nab_real_series_v1/protocol_runs.json"
    manifest_path = ROOT / "docs/evidence/nab-real-series-v1/manifest.json"
    if result_path.exists() or manifest_path.exists():
        raise FileExistsError("Versioned NAB real-series artifacts already exist")
    result_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    result_path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    manifest = {
        "experiment_id": payload["experiment_id"],
        "status": payload["status"],
        "source_revision": source_revision,
        "adapter_source_sha256": source_sha,
        "nab_commit": NAB_COMMIT,
        "result_path": str(result_path.relative_to(ROOT)),
        "result_bytes": result_path.stat().st_size,
        "result_sha256": hashlib.sha256(result_path.read_bytes()).hexdigest(),
        "dataset_count": len(dataset_specs),
        "method_count": len(METHODS),
        "seed_count": len(payload["seeds"]),
        "logical_run_count": sum(len(row["observations"]) for row in records),
        "variant_observation_count": sum(len(row["observations"]) for row in records),
        "not_applicable_count": sum(o["status"] == "not_applicable"
                                     for r in records for o in r["observations"]),
        "started_unix": started,
    }
    manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
