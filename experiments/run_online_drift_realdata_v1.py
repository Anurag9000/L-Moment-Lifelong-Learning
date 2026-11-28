"""Compare River Page-Hinkley/ADWIN on controlled causal score streams."""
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
from river.drift import ADWIN, PageHinkley

from lmoment_lifelong.benchmark_protocol import content_hash, run_adapter
from lmoment_lifelong.statistics import lmoments

ROOT = Path(__file__).resolve().parents[1]
SEEDS = (0, 1, 2)
VARIANTS = ("ORIGINAL", "LM5", "LM10", "MOM5", "MOM10", "NAIVE")
METHODS = (
    ("CD-02", "PageHinkley", "river.drift.PageHinkley"),
    ("CD-03", "ADWIN", "river.drift.ADWIN"),
)
REFERENCE_SIZE = 256
BLOCK_SIZE = 32
STABLE_BLOCKS = 24
SHIFT_BLOCKS = 24
CHANGE_BLOCK = STABLE_BLOCKS


def _applicability(method: str) -> dict:
    rows = {}
    for variant in VARIANTS:
        if variant == "ORIGINAL":
            cls, rationale = "reference", f"unchanged River {method} on rolling mean-shift scores"
        elif variant.startswith("LM"):
            cls, rationale = "core", "L-moment discrepancy defines the causal input score; River detector is unchanged"
        elif variant.startswith("MOM"):
            cls, rationale = "control", "ordinary central-moment discrepancy score over the same rolling blocks"
        else:
            cls, rationale = "control", "fixed-quantile discrepancy score as a naive distribution-shape control"
        rows[variant] = {"class": cls, "rationale": rationale}
    return rows


def _make_stream(seed: int) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    reference = rng.normal(size=REFERENCE_SIZE)
    stationary = rng.normal(size=(STABLE_BLOCKS, BLOCK_SIZE))
    gamma = rng.gamma(shape=2.0, scale=1.0, size=(SHIFT_BLOCKS, BLOCK_SIZE))
    shape_shift = (gamma - 2.0) / np.sqrt(2.0)
    return reference, np.vstack((stationary, shape_shift))


def _score_series(reference: np.ndarray, blocks: np.ndarray, variant: str) -> np.ndarray:
    ref = np.asarray(reference, dtype=np.float64).reshape(-1)
    blocks = np.asarray(blocks, dtype=np.float64)
    if blocks.ndim != 2 or blocks.shape[1] < 10 or len(ref) < 10:
        raise ValueError("Reference and evaluation windows need at least ten samples")
    if not np.isfinite(ref).all() or not np.isfinite(blocks).all():
        raise ValueError("Drift streams must be finite")
    if variant == "ORIGINAL":
        scale = max(float(np.std(ref, ddof=1)), 1e-8)
        return np.asarray([
            abs(float(np.mean(block) - np.mean(ref)))
            / (scale * np.sqrt(1 / len(ref) + 1 / len(block)))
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
        ref_z = (ref - center) / scale
        baseline = np.asarray([np.mean(ref_z ** power) for power in range(1, order + 1)])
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


def _new_detector(method: str, configuration: dict):
    if method == "PageHinkley":
        return PageHinkley(
            min_instances=configuration["min_instances"],
            delta=configuration["delta"],
            threshold=configuration["threshold"],
            alpha=configuration["alpha"],
            mode="up",
        )
    if method == "ADWIN":
        return ADWIN(
            delta=configuration["delta"],
            clock=configuration["clock"],
            max_buckets=configuration["max_buckets"],
            min_window_length=configuration["min_window_length"],
            grace_period=configuration["grace_period"],
        )
    raise ValueError(method)


def _runner(method: str):
    def run(data, seed, configuration, variants):
        del seed
        reference, blocks = data["reference"], data["evaluation_blocks"]
        output = {}
        for variant in variants:
            detector = _new_detector(method, configuration)
            scores = []
            alarms = []
            for block in blocks:
                score = float(_score_series(reference, block[None, :], variant)[0])
                scores.append(score)
                detector.update(score)
                alarms.append(bool(detector.drift_detected))
            output[variant] = {
                "output": {"score_series": np.asarray(scores),
                           "alarm_series": np.asarray(alarms, dtype=np.bool_)},
                "mechanism_active": variant != "ORIGINAL",
                "mechanism_inactive_reason": "unchanged River reference detector and mean score" if variant == "ORIGINAL" else None,
            }
        return output
    return run


def _scorer(variant, output, evaluator):
    del variant
    alarms = np.asarray(output["alarm_series"], dtype=bool)
    change = int(evaluator["change_block_index"])
    false_alarms = np.flatnonzero(alarms[:change])
    detected = np.flatnonzero(alarms[change:])
    delay = int(detected[0]) if len(detected) else None
    return {
        "detected": bool(delay is not None),
        "detection_delay_blocks": delay,
        "stable_false_alarms": len(false_alarms),
        "stable_false_alarm_rate": float(len(false_alarms) / max(change, 1)),
        "first_false_alarm_block": int(false_alarms[0]) if len(false_alarms) else None,
        "coverage": 1.0,
        "detector_score_series": np.asarray(output["score_series"], dtype=float).tolist(),
        "drift_alarm_series": alarms.astype(int).tolist(),
    }


def _source_sha256() -> str:
    digest = hashlib.sha256()
    for path in (
        Path(__file__).resolve(),
        ROOT / "src/lmoment_lifelong/benchmark_protocol.py",
        ROOT / "src/lmoment_lifelong/statistics.py",
    ):
        digest.update(str(path.relative_to(ROOT)).encode())
        digest.update(b"\0")
        digest.update(path.read_bytes())
    return digest.hexdigest()


def main():
    if importlib.metadata.version("river") != "0.27.0":
        raise RuntimeError("Install the pinned optional dependency: river==0.27.0")
    started = time.time()
    source_revision = subprocess.check_output(
        ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True
    ).strip()
    source_sha = _source_sha256()
    streams = {seed: _make_stream(seed) for seed in SEEDS}
    stream_hash = content_hash({
        str(seed): {"reference": pair[0], "evaluation_blocks": pair[1]}
        for seed, pair in streams.items()
    })
    records = []
    methods = []
    for algorithm_id, method, reference_name in METHODS:
        methods.append({"algorithm_id": algorithm_id, "method": method, "reference": reference_name})
        if method == "PageHinkley":
            configuration = {
                "min_instances": 8, "delta": 0.005, "threshold": 5.0,
                "alpha": 0.9999, "mode": "up",
            }
        else:
            configuration = {
                "delta": 0.002, "clock": 1, "max_buckets": 5,
                "min_window_length": 5, "grace_period": 8,
            }
        for seed, (reference, blocks) in streams.items():
            record = run_adapter(
                experiment_id="river_change_detection_shape_shift_v1",
                algorithm_id=f"SYNTHETIC:{algorithm_id}",
                method=method,
                reference_implementation=reference_name,
                applicability=_applicability(method),
                runner=_runner(method),
                scorer=_scorer,
                data={"reference": reference, "evaluation_blocks": blocks},
                evaluator_data={
                    "change_block_index": CHANGE_BLOCK,
                    "block_size": BLOCK_SIZE,
                    "change_is_evaluator_only": True,
                },
                seed=seed,
                configuration={
                    **configuration,
                    "score_protocol": "non-overlapping block score against frozen reference; detector updated sequentially",
                    "reference_size": REFERENCE_SIZE,
                    "block_size": BLOCK_SIZE,
                    "six_variants": list(VARIANTS),
                },
                source_revision=source_revision,
                adapter_source_sha256=source_sha,
            )
            record["dataset_id"] = "synthetic_equal_mean_variance_shape_shift"
            record["family"] = "change_detection"
            records.append(record)

    payload = {
        "schema": 1,
        "experiment_id": "river_change_detection_shape_shift_v1",
        "status": "controlled_synthetic_change_detection_pilot_not_confirmatory",
        "source_revision": source_revision,
        "adapter_source_sha256": source_sha,
        "python": sys.version,
        "platform": platform.platform(),
        "execution_resources": {"device": "CPU", "gpu_used": False, "logical_cpu_count": os.cpu_count()},
        "numpy": np.__version__,
        "river": importlib.metadata.version("river"),
        "seeds": list(SEEDS),
        "variants": list(VARIANTS),
        "methods": methods,
        "datasets": {
            "synthetic_equal_mean_variance_shape_shift": {
                "dataset_id": "synthetic_equal_mean_variance_shape_shift",
                "dataset_source": "seeded Gaussian reference, stationary Gaussian windows, and standardized Gamma(shape=2) shift windows",
                "dataset_source_url": "https://numpy.org/doc/stable/reference/random/generator.html",
                "dataset_docs": "https://numpy.org/doc/stable/reference/random/generator.html",
                "dataset_shape": [REFERENCE_SIZE + (STABLE_BLOCKS + SHIFT_BLOCKS) * BLOCK_SIZE, 1],
                "feature_sha256": stream_hash,
                "source_file_receipts": {},
                "preprocessing": "no learned preprocessing; generated using NumPy default_rng per seed",
                "split": "frozen 256-value reference followed by 24 stable 32-value blocks and 24 shift 32-value blocks",
                "provenance_note": "Each seed uses a frozen reference window, then disjoint evaluation blocks. After the evaluator-only boundary, the source changes from N(0,1) to a population-standardized Gamma(shape=2) distribution with equal population mean and variance but different shape. Detector inputs are generated sequential block scores against the frozen reference; detector updates are sequential and do not receive the change boundary.",
                "change_block_index": CHANGE_BLOCK,
                "block_size": BLOCK_SIZE,
            }
        },
        "interpretation_notes": [
            "The named River Page-Hinkley and ADWIN detector implementations are unchanged; LM5/LM10 alter only the causal scalar score supplied to the detector.",
            "ORIGINAL uses a standardized rolling mean discrepancy. LM5/LM10 use differences in unbiased sample L-moments; MOM5/MOM10 use ordinary standardized central power moments; NAIVE uses fixed quantile discrepancies.",
            "The shift boundary is evaluator-only. The detector receives reference and chronological blocks, never a change label or boundary index.",
            "Page-Hinkley and ADWIN parameters are fixed a priori and are not tuned on evaluation streams. False alarms and detection delay are both reported.",
        ],
        "limitations": [
            "Controlled synthetic shift only; not a real time-series validation.",
            "Only one equal-mean/equal-variance skew shift and three seeds are covered.",
            "Detector parameters are fixed rather than independently calibrated to matched false-alarm rates.",
            "No downstream task utility or adaptation benefit is measured.",
        ],
        "records": records,
    }
    result_path = ROOT / "results/river_change_v1/protocol_runs.json"
    manifest_path = ROOT / "docs/evidence/river-change-v1/manifest.json"
    if result_path.exists() or manifest_path.exists():
        raise FileExistsError("Versioned River change-detection artifacts already exist")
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
        "dataset_count": 1,
        "method_count": len(methods),
        "seed_count": len(SEEDS),
        "logical_run_count": sum(len(row["observations"]) for row in records),
        "variant_observation_count": sum(len(row["observations"]) for row in records),
        "not_applicable_count": 0,
        "started_unix": started,
    }
    manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
