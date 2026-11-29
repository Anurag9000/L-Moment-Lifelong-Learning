import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "experiments"))
import run_agglomerative_realdata_v1 as agglomerative_benchmark

sys.path.pop(0)


def test_ward_adapter_reports_active_variants_and_batch_discovery_metrics():
    rng = np.random.default_rng(304)
    features = np.vstack((rng.normal(-1, 0.2, size=(40, 4)),
                          rng.normal(1, 0.2, size=(40, 4))))
    labels = np.repeat([0, 1], 40)
    variants = ("ORIGINAL", "LM5", "LM10", "MOM5", "MOM10", "NAIVE")
    outcomes = agglomerative_benchmark._runner(
        {"cluster_features": features}, seed=0,
        configuration={"n_clusters": 2}, variants=variants,
    )
    assert set(outcomes) == set(variants)
    for variant in variants:
        result = outcomes[variant]["output"]
        assert result["predictions"].shape == labels.shape
        assert result["training_cluster_count"] == 2
        assert np.isfinite(result["fit_seconds"])
        assert outcomes[variant]["mechanism_active"] is (variant != "ORIGINAL")
        metrics = agglomerative_benchmark._scorer(
            variant, result, {"labels": labels, "n_clusters": 2}
        )
        assert metrics["coverage"] == 1.0
        assert metrics["prequential_status"] == "not_applicable"
        assert metrics["configuration_comparable"] is True
        assert metrics["mechanism_active"] is (variant != "ORIGINAL")
