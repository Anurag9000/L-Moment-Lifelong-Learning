import numpy as np
import pytest

from lmoment_lifelong.medoids import PAM


def test_pam_build_swap_returns_observed_medoids_and_optimal_two_blobs():
    x = np.array([[0.0], [1.0], [2.0], [10.0], [11.0], [12.0]])
    model = PAM(2).fit(x)
    assert model.converged_
    assert model.inertia_ == pytest.approx(4.0)
    assert set(model.medoid_indices_) == {1, 4}
    assert np.isin(model.medoids_, x).all()
    np.testing.assert_array_equal(model.predict(x), model.labels_)


def test_pam_is_deterministic_and_matches_nearest_medoid_objective():
    rng = np.random.default_rng(21)
    x = np.r_[rng.normal(-2, 0.5, size=(20, 3)),
              rng.normal(2, 0.5, size=(20, 3))]
    first, second = PAM(2).fit(x), PAM(2).fit(x)
    np.testing.assert_array_equal(first.medoid_indices_, second.medoid_indices_)
    np.testing.assert_array_equal(first.labels_, second.labels_)
    nearest = np.linalg.norm(x[:, None, :] - first.medoids_[None, :, :], axis=2).min(axis=1)
    assert first.inertia_ == pytest.approx(float(nearest.sum()))


@pytest.mark.parametrize("x, k", [
    (np.ones((2, 1)), 3),
    (np.array([[0.0], [np.nan]]), 1),
    (np.array([1.0, 2.0]), 1),
])
def test_pam_rejects_invalid_inputs(x, k):
    with pytest.raises(ValueError):
        PAM(k).fit(x)


def test_pam_predict_checks_fitted_state_and_feature_count():
    model = PAM(1)
    with pytest.raises(RuntimeError):
        model.predict(np.ones((1, 2)))
    model.fit(np.array([[0.0, 0.0], [1.0, 1.0]]))
    with pytest.raises(ValueError, match="Feature dimension"):
        model.predict(np.ones((1, 3)))
