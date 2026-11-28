import numpy as np
import importlib.util
from pathlib import Path

_path = Path(__file__).parents[1] / "experiments" / "cross_family_lm_benchmark.py"
_spec = importlib.util.spec_from_file_location("cross_family_lm_benchmark", _path)
_benchmark = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_benchmark)
MomentAugmenter = _benchmark.MomentAugmenter
_change = _benchmark._change


def test_moment_augmenters_are_training_fitted_and_have_expected_dimensions():
    train = np.arange(120, dtype=float).reshape(40, 3)
    other = np.ones((5, 3)) * 10000
    for order in (5, 10):
        fitted = MomentAugmenter(order).fit(train)
        before = fitted.weights_.copy()
        transformed = fitted.transform(other)
        assert transformed.shape == (5, 3 * (order - 1))
        np.testing.assert_array_equal(fitted.weights_, before)
        np.testing.assert_array_equal(transformed[:, :3], other)


def test_change_detection_family_emits_all_frozen_variants():
    rows = _change(7)
    assert {row["variant"] for row in rows} == {"ORIGINAL", "LM5", "LM10", "MOM5", "MOM10"}
    assert all("threshold" in row and "detection_delay" in row for row in rows)
