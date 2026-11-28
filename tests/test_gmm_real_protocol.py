import runpy
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
MODULE = runpy.run_path(str(ROOT / "experiments/run_gmm_real_protocol_v1.py"))
BASE = MODULE["BASE"]


def test_gaussian_mixture_adapter_runs_all_variants_with_finite_metrics():
    train, test, test_y, metadata = BASE["_dataset_split"]("wine", seed=0)
    learner = {key: value for key, value in metadata.items()
               if key != "source_file_receipts"}
    config = {
        **learner,
        "n_components": 3,
        "n_init": 2,
        "max_iter": 50,
        "tol": 1e-3,
        "reg_covar": 1e-4,
    }
    output = MODULE["_runner"](
        {"train_features": train, "test_features": test},
        0, config, BASE["VARIANTS"],
    )
    assert set(output) == set(BASE["VARIANTS"])
    for variant, row in output.items():
        assert row["mechanism_active"] is (variant != "ORIGINAL")
        metrics = MODULE["_scorer"](
            variant, row["output"], {"test_labels": test_y})
        assert np.isfinite(list(metrics.values())).all()
        assert metrics["coverage"] == 1.0
