import runpy
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
pytest.importorskip("river")
MODULE = runpy.run_path(str(ROOT / "experiments/run_online_drift_realdata_v1.py"))


def test_river_detectors_run_each_causal_score_variant():
    reference, blocks = MODULE["_make_stream"](seed=12)
    data = {"reference": reference, "evaluation_blocks": blocks}
    for method, configuration in (
        ("PageHinkley", {"min_instances": 8, "delta": 0.005,
                          "threshold": 5.0, "alpha": 0.9999, "mode": "up"}),
        ("ADWIN", {"delta": 0.002, "clock": 1, "max_buckets": 5,
                   "min_window_length": 5, "grace_period": 8}),
    ):
        output = MODULE["_runner"](method)(data, 12, configuration, MODULE["VARIANTS"])
        assert set(output) == set(MODULE["VARIANTS"])
        for variant, result in output.items():
            assert result["mechanism_active"] is (variant != "ORIGINAL")
            metrics = MODULE["_scorer"](
                variant, result["output"], {"change_block_index": MODULE["CHANGE_BLOCK"]})
            assert len(metrics["detector_score_series"]) == len(blocks)
            assert len(metrics["drift_alarm_series"]) == len(blocks)
            assert np.isfinite(metrics["detector_score_series"]).all()
            assert metrics["stable_false_alarms"] >= 0
            assert metrics["stable_false_alarm_rate"] >= 0.0
