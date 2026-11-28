import runpy
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
MODULE = runpy.run_path(str(ROOT / "experiments/run_clustering_discovery_report_v1.py"))


def test_hungarian_mapped_accuracy_is_full_coverage_and_static_prequential_is_explicit():
    scorer = MODULE["_scorer_for"]()
    labels = np.array([0, 0, 1, 1, 2, 2])
    prediction = np.array([7, 7, 4, 4, 9, 9])
    metrics = scorer("LM5", {"predictions": prediction}, {"test_labels": labels})
    assert metrics["full_mapped_accuracy"] == 1.0
    assert metrics["coverage"] == 1.0
    assert metrics["mapping_protocol"] == "evaluation_set_hungarian"
    assert metrics["prequential_status"] == "not_applicable"
    assert metrics["configuration_comparable"] is True
    assert metrics["mechanism_active"] is True


def test_abstentions_reduce_full_mapped_accuracy_and_coverage():
    scorer = MODULE["_scorer_for"]()
    labels = np.array([0, 0, 1, 1])
    prediction = np.array([0, 0, -1, -1])
    metrics = scorer("ORIGINAL", {"predictions": prediction}, {"test_labels": labels})
    assert metrics["coverage"] == 0.5
    assert metrics["full_mapped_accuracy"] == 0.5
    assert metrics["covered_mapped_accuracy"] == 1.0
    assert metrics["mechanism_active"] is False
    assert metrics["mechanism_inactive_reason"]
