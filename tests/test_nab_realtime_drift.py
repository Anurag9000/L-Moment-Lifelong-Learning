import runpy
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
pytest.importorskip("river")
MODULE = runpy.run_path(str(ROOT / "experiments/run_nab_realtime_drift_v1.py"))


def test_all_six_block_scores_are_finite_and_order_ten_is_supported():
    rng = np.random.default_rng(7)
    reference = rng.normal(size=256)
    blocks = rng.normal(size=(5, 24))
    for variant in MODULE["VARIANTS"]:
        scores = MODULE["_score_series"](reference, blocks, variant)
        assert scores.shape == (5,)
        assert np.isfinite(scores).all()


def test_series_loader_preserves_an_out_of_order_source_timestamp(tmp_path):
    path = tmp_path / "series.csv"
    path.write_text(
        "timestamp,value\n2020-01-01 00:05:00,1.0\n2020-01-01 00:00:00,2.0\n"
    )
    timestamps, values = MODULE["_load_csv"](path)
    assert timestamps == ["2020-01-01 00:05:00", "2020-01-01 00:00:00"]
    np.testing.assert_array_equal(values, [1.0, 2.0])


def test_calibration_obeys_alarm_budget_and_is_reproducible():
    scores = np.array([0.2, 0.4, 0.1, 0.5, 0.3, 0.7, 0.2, 0.4, 0.3, 0.1])
    for method in ("PageHinkley", "ADWIN"):
        first = MODULE["_calibrate"](method, scores)
        second = MODULE["_calibrate"](method, scores)
        assert first == second
        assert first["selected_calibration_alarms"] <= MODULE["MAX_CALIBRATION_ALARMS"]
        assert len(first["candidate_results"]) >= 5


def test_event_scorer_uses_window_membership_and_separates_false_alarms():
    start = datetime(2020, 1, 1)
    times = [(start + timedelta(minutes=i)).isoformat() for i in range(6)]
    result = MODULE["_scorer"]("LM5", {
        "alarm_series": np.array([True, False, True, False, True, False]),
        "score_series": np.ones(6),
        "calibration": {"parameter_name": "threshold", "selected_parameter": 2.0,
                        "selected_calibration_alarms": 0, "calibration_block_count": 8},
    }, {
        "evaluation_timestamps": times,
        "event_windows": [{
            "start": times[1], "end": times[3], "label_timestamp": times[2],
        }],
    })
    assert result["event_count"] == 1
    assert result["detected_event_count"] == 1
    assert result["event_recall"] == 1.0
    assert result["false_alarm_count"] == 2
    assert result["mean_delay_from_window_start_minutes"] == 1.0
    assert result["mean_offset_from_label_minutes"] == 0.0
    assert result["coverage"] == 1.0


def test_runner_receives_no_labels_and_returns_all_active_score_variants():
    rng = np.random.default_rng(11)
    data = {
        "reference": rng.normal(size=256),
        "calibration_blocks": rng.normal(size=(10, 24)),
        "evaluation_blocks": rng.normal(size=(4, 24)),
    }
    output = MODULE["_runner"]("PageHinkley")(
        data, 0, {}, MODULE["VARIANTS"])
    assert set(output) == set(MODULE["VARIANTS"])
    for variant, row in output.items():
        assert row["mechanism_active"] is (variant != "ORIGINAL")
        assert len(row["output"]["alarm_series"]) == 4
        assert row["output"]["calibration"]["selected_calibration_alarms"] <= 1
