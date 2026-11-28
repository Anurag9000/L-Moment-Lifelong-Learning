import sys
from pathlib import Path

import numpy as np
from sklearn.cluster import DBSCAN

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "experiments"))
import run_dbscan_realdata_v1 as dbscan_benchmark
import run_dbscan_realdata_v2 as dbscan_silhouette_benchmark

sys.path.pop(0)


def test_nearest_core_extension_abstains_outside_fitted_epsilon():
    train = np.array([[0.0, 0.0], [0.05, 0.0], [0.0, 0.05],
                      [3.0, 3.0], [3.05, 3.0], [3.0, 3.05]])
    model = DBSCAN(eps=0.2, min_samples=3).fit(train)
    test = np.array([[0.02, 0.02], [3.02, 3.02], [1.5, 1.5]])
    predicted = dbscan_benchmark._assign_to_training_cores(model, test)
    assert predicted[0] == model.labels_[0]
    assert predicted[1] == model.labels_[3]
    assert predicted[2] == -1


def test_dbscan_runner_uses_active_feature_intervention_and_label_free_epsilon():
    rng = np.random.default_rng(203)
    train = np.vstack((rng.normal(-1, 0.12, size=(60, 3)),
                       rng.normal(1, 0.12, size=(60, 3))))
    test = np.vstack((rng.normal(-1, 0.12, size=(12, 3)),
                      rng.normal(1, 0.12, size=(12, 3))))
    config = {"min_samples": 5, "epsilon_quantile": 0.9}
    out = dbscan_benchmark._runner(
        {"train_features": train, "test_features": test},
        seed=0,
        configuration=config,
        variants=("ORIGINAL", "LM5", "LM10", "MOM5", "MOM10", "NAIVE"),
    )
    assert set(out) == {"ORIGINAL", "LM5", "LM10", "MOM5", "MOM10", "NAIVE"}
    assert out["ORIGINAL"]["mechanism_active"] is False
    assert "unchanged DBSCAN reference" in out["ORIGINAL"]["mechanism_inactive_reason"]
    for variant in ("LM5", "LM10", "MOM5", "MOM10", "NAIVE"):
        assert out[variant]["mechanism_active"] is True
        result = out[variant]["output"]
        assert np.isfinite(result["epsilon"]) and result["epsilon"] > 0
        assert result["predictions"].shape == (len(test),)
        assert result["active_feature_count"] > 0


def test_dbscan_configuration_has_a_deterministic_training_only_epsilon():
    rng = np.random.default_rng(204)
    x = rng.normal(size=(80, 4))
    first = dbscan_benchmark._calibrated_epsilon(x, min_samples=5, quantile=0.9)
    second = dbscan_benchmark._calibrated_epsilon(x, min_samples=5, quantile=0.9)
    assert first == second and np.isfinite(first) and first > 0


def test_silhouette_coverage_epsilon_selection_rejects_single_cluster_candidates():
    rng = np.random.default_rng(205)
    train = np.vstack((rng.normal(-1, 0.12, size=(60, 3)),
                       rng.normal(1, 0.12, size=(60, 3))))
    epsilon, selection = dbscan_silhouette_benchmark._select_epsilon(
        train, min_samples=5, seed=3
    )
    selected = selection["selected_candidate"]
    assert epsilon > 0 and selection["fallback_no_valid_partition"] is False
    assert selected["training_cluster_count"] >= 2
    assert selected["selection_score"] is not None
    assert len(selection["candidate_diagnostics"]) == 9
    assert all(item["selection_score"] is None or item["training_cluster_count"] >= 2
               for item in selection["candidate_diagnostics"])


def test_dbscan_v2_smoke_keeps_selection_and_heldout_prediction_separate():
    rng = np.random.default_rng(206)
    train = np.vstack((rng.normal(-1, 0.12, size=(60, 3)),
                       rng.normal(1, 0.12, size=(60, 3))))
    test = np.vstack((rng.normal(-1, 0.12, size=(12, 3)),
                      rng.normal(1, 0.12, size=(12, 3))))
    output = dbscan_silhouette_benchmark._runner(
        {"train_features": train, "test_features": test},
        seed=2,
        configuration={"min_samples": 5},
        variants=("ORIGINAL", "LM5", "LM10", "MOM5", "MOM10", "NAIVE"),
    )
    assert set(output) == {"ORIGINAL", "LM5", "LM10", "MOM5", "MOM10", "NAIVE"}
    for variant, record in output.items():
        result = record["output"]
        assert len(result["predictions"]) == len(test)
        assert result["training_cluster_count"] >= 2
        assert result["epsilon_selection"]["selected_candidate"]["selection_score"] is not None
        assert record["mechanism_active"] is (variant != "ORIGINAL")
