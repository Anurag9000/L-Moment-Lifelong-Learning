import runpy
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
MODULE = runpy.run_path(str(ROOT / "experiments/run_normal_only_anomaly_realdata_v1.py"))


def test_training_data_contains_only_predeclared_normal_features():
    data, evaluator, metadata = MODULE["_normal_only_split"]("wine", seed=3)
    assert set(data) == {"normal_train_features", "test_features"}
    assert "anomaly_labels" not in data
    assert metadata["inlier_training_count"] < metadata["training_rows_used"]
    assert metadata["anomaly_class"] == 2
    assert set(np.unique(evaluator["anomaly_labels"])) == {0, 1}
    assert np.isfinite(data["normal_train_features"]).all()
    assert np.isfinite(data["test_features"]).all()


def test_four_novelty_reference_estimators_score_heldout_rows():
    data, evaluator, _ = MODULE["_normal_only_split"]("wine", seed=2)
    for _algorithm_id, method, _reference in MODULE["METHODS"]:
        model = MODULE["_fit"](method, data["normal_train_features"], seed=2,
                               parameters=MODULE["ESTIMATOR_PARAMETERS"][method])
        score = -model.score_samples(data["test_features"])
        metrics = MODULE["_scorer"](
            "ORIGINAL", {"anomaly_score": score,
             "normal_training_count": len(data["normal_train_features"])}, evaluator)
        assert score.shape == evaluator["anomaly_labels"].shape
        assert np.isfinite(score).all()
        assert np.isfinite(metrics["roc_auc"])
        assert np.isfinite(metrics["average_precision"])
        assert metrics["coverage"] == 1.0
