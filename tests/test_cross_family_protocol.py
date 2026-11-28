import runpy
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
MODULE = runpy.run_path(str(ROOT / "experiments/run_cross_family_protocol_v2.py"))
SUMMARY = runpy.run_path(str(ROOT / "scripts/summarize_cross_family_protocol.py"))


def test_kde_naive_is_a_distinct_active_silverman_control():
    data, _, config = MODULE["_density_data"](seed=0)
    results = MODULE["_density_runner"](data, 0, config, MODULE["VARIANTS"])
    reference = results["ORIGINAL"]
    naive = results["NAIVE"]
    assert reference["mechanism_active"] is False
    assert naive["mechanism_active"] is True
    assert reference["output"]["bandwidth"] != naive["output"]["bandwidth"]
    assert np.isfinite(naive["output"]["log_density"]).all()


def test_causal_window_adapter_records_only_windows_with_full_reference_history():
    data, _, config = MODULE["_change_data"](seed=2)
    results = MODULE["_change_runner"](data, 2, config, MODULE["VARIANTS"])
    ends = results["ORIGINAL"]["output"]["window_ends"]
    scores = results["ORIGINAL"]["output"]["scores"]
    assert ends[0] == 2 * config["window"]
    assert len(ends) == len(scores)
    assert np.all(np.diff(ends) == config["step"])
    assert results["ORIGINAL"]["mechanism_active"] is False


def test_protocol_summary_keeps_seed_counts_missingness_and_numeric_range():
    payload = {"records": [
        {"family": "f", "observations": [
            {"status": "executed", "method": "m", "variant": "LM5",
             "metrics": {"score": 1.0, "detected": True, "delay": None}},
            {"status": "executed", "method": "m", "variant": "LM5",
             "metrics": {"score": 3.0, "detected": False, "delay": 4}},
        ]}
    ]}
    rows = {r["metric"]: r for r in SUMMARY["summarize"](payload)}
    assert rows["score"]["n"] == 2
    assert rows["score"]["mean"] == 2.0
    assert rows["score"]["minimum"] == 1.0
    assert rows["score"]["maximum"] == 3.0
    assert rows["detected"]["mean"] == 0.5
    assert rows["delay"]["n"] == 1
    assert rows["delay"]["missing_n"] == 1
