import numpy as np
import pytest

from lmoment_lifelong.clara import CLARA
from lmoment_lifelong.clarans import CLARANS
from lmoment_lifelong.fuzzy_cmeans import FuzzyCMeans, FuzzyCMeansPlusPlus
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


def _definition_level_build_swap(x, n_clusters, max_iter=300):
    """Small, direct PAM reference following upstream BUILD/SWAP pseudocode."""
    distances = np.linalg.norm(x[:, None, :] - x[None, :, :], axis=2)
    medoids = [int(np.argmin(distances.sum(axis=0)))]
    nearest = distances[:, medoids[0]].copy()
    while len(medoids) < n_clusters:
        candidates = [index for index in range(len(x)) if index not in medoids]
        reductions = [sum(max(0.0, nearest[j] - distances[candidate, j])
                          for j in candidates) for candidate in candidates]
        maximum = max(reductions)
        # Upstream BUILD uses >= and therefore selects the last exact tie.
        selected_position = max(i for i, reduction in enumerate(reductions)
                                if reduction == maximum)
        candidate = candidates[selected_position]
        medoids.append(candidate)
        nearest = np.minimum(nearest, distances[:, candidate])

    objective = float(np.min(distances[:, medoids], axis=1).sum())
    converged = False
    swaps = 0
    for _ in range(max_iter):
        selected = set(medoids)
        best_objective = objective
        best_swap = None
        # Upstream SWAP iterates non-medoids first, then medoid slots; strict
        # improvement preserves the first pair when equal-cost swaps tie.
        for candidate in (index for index in range(len(x)) if index not in selected):
            for slot in range(n_clusters):
                proposal = medoids.copy()
                proposal[slot] = candidate
                proposal_objective = float(np.min(distances[:, proposal], axis=1).sum())
                if proposal_objective < best_objective:
                    best_objective = proposal_objective
                    best_swap = slot, candidate
        if best_swap is None:
            converged = True
            break
        medoids[best_swap[0]] = best_swap[1]
        objective = best_objective
        swaps += 1
    return np.asarray(medoids), objective, converged, swaps


@pytest.mark.parametrize("seed", [0, 4, 19])
def test_pam_matches_definition_level_reference_including_tie_order(seed):
    rng = np.random.default_rng(seed)
    x = np.r_[rng.normal(-2, 0.7, size=(9, 2)),
              rng.normal(2, 0.7, size=(9, 2)),
              [[-2.0, -2.0], [2.0, 2.0]]]
    expected_medoids, expected_objective, expected_converged, expected_swaps = (
        _definition_level_build_swap(x, 2)
    )
    actual = PAM(2).fit(x)
    np.testing.assert_array_equal(actual.medoid_indices_, expected_medoids)
    assert actual.inertia_ == pytest.approx(expected_objective)
    assert actual.converged_ is expected_converged
    assert actual.n_swaps_ == expected_swaps


def test_pam_build_and_swap_ties_follow_upstream_iteration_order():
    x = np.array([[-2.0], [-1.0], [1.0], [2.0], [-2.0], [2.0]])
    expected_medoids, expected_objective, expected_converged, expected_swaps = (
        _definition_level_build_swap(x, 2)
    )
    actual = PAM(2).fit(x)
    np.testing.assert_array_equal(actual.medoid_indices_, expected_medoids)
    assert actual.inertia_ == pytest.approx(expected_objective)
    assert actual.converged_ is expected_converged
    assert actual.n_swaps_ == expected_swaps


def test_clara_uses_deterministic_subsamples_and_scores_full_training_set():
    rng = np.random.default_rng(31)
    x = np.r_[rng.normal(-3, 0.3, size=(25, 2)),
              rng.normal(3, 0.3, size=(25, 2))]
    first = CLARA(2, n_sampling=20, n_samples=4, random_state=5).fit(x)
    second = CLARA(2, n_sampling=20, n_samples=4, random_state=5).fit(x)
    np.testing.assert_array_equal(first.medoid_indices_, second.medoid_indices_)
    assert first.sample_size_ == 20
    assert first.n_samples_ == 4
    assert np.all(first.medoid_indices_ < len(x))
    expected = np.linalg.norm(x[:, None, :] - first.medoids_[None, :, :], axis=2).min(axis=1).sum()
    assert first.inertia_ == pytest.approx(expected)
    np.testing.assert_array_equal(first.predict(x), second.predict(x))
    rng_samples = np.random.default_rng(5)
    costs = []
    candidates = []
    for _ in range(4):
        indices = np.sort(rng_samples.choice(len(x), size=20, replace=False))
        medoids = indices[PAM(2).fit(x[indices]).medoid_indices_]
        candidates.append(medoids)
        costs.append(np.linalg.norm(x[:, None, :] - x[medoids][None, :, :], axis=2)
                     .min(axis=1).sum())
    assert first.inertia_ == pytest.approx(min(costs))
    assert any(np.array_equal(first.medoid_indices_, candidate)
               for candidate, cost in zip(candidates, costs) if cost == min(costs))


def test_clara_rejects_invalid_sample_configuration():
    with pytest.raises(ValueError, match="at least n_clusters"):
        CLARA(3, n_sampling=2)


def test_clarans_is_reproducible_and_scores_all_training_rows():
    rng = np.random.default_rng(101)
    x = np.r_[rng.normal(-3, 0.35, size=(12, 2)),
              rng.normal(3, 0.35, size=(12, 2))]
    first = CLARANS(2, num_local=3, max_neighbors=40, random_state=7).fit(x)
    second = CLARANS(2, num_local=3, max_neighbors=40, random_state=7).fit(x)
    np.testing.assert_array_equal(first.medoid_indices_, second.medoid_indices_)
    assert first.inertia_ == pytest.approx(
        np.linalg.norm(x[:, None, :] - first.medoids_[None, :, :], axis=2)
        .min(axis=1).sum()
    )
    assert first.local_minima_ == 3
    assert first.neighbors_examined_ >= 3 * first.max_neighbors_
    np.testing.assert_array_equal(first.predict(x), second.predict(x))


def test_clarans_default_parameter_follows_paper_recommendation_and_caps_graph():
    x = np.arange(10, dtype=float).reshape(-1, 1)
    result = CLARANS(2, random_state=1).fit(x)
    assert result.max_neighbors_ == min(2 * 8, max(250, int(np.ceil(0.0125 * 16))))
    assert result.local_minima_ == 2


def test_fuzzy_cmeans_membership_and_center_updates_match_definition():
    x = np.array([[-3.0], [-2.0], [2.0], [3.0]])
    model = FuzzyCMeans(2, fuzzifier=2, max_iter=300, tolerance=1e-10,
                        random_state=4).fit(x)
    memberships = model.membership_
    assert memberships.shape == (4, 2)
    np.testing.assert_allclose(memberships.sum(axis=1), 1.0, atol=1e-12)
    expected_centers = (memberships**2).T @ x / (memberships**2).sum(axis=0)[:, None]
    np.testing.assert_allclose(model.cluster_centers_, expected_centers, atol=1e-12)
    expected_objective = np.sum(
        memberships**2 * np.linalg.norm(x[:, None, :] - model.cluster_centers_[None, :, :],
                                        axis=2)**2
    )
    assert model.objective_ == pytest.approx(expected_objective)
    assert model.converged_
    np.testing.assert_allclose(model.predict_proba(x), memberships, atol=1e-8)


def test_fuzzy_cmeans_exact_zero_distances_split_membership_equally():
    membership = FuzzyCMeans._memberships(np.array([[0.0, 0.0, 2.0], [1.0, 2.0, 4.0]]), 2)
    np.testing.assert_allclose(membership[0], [0.5, 0.5, 0.0])
    np.testing.assert_allclose(membership.sum(axis=1), 1.0)


def test_fuzzy_cmeans_accepts_and_normalizes_explicit_initial_memberships():
    x = np.array([[0.0], [1.0], [8.0], [9.0]])
    initial = np.array([[2.0, 0.0], [1.0, 1.0], [0.0, 2.0], [0.0, 5.0]])
    model = FuzzyCMeans(2, random_state=12).fit(x, initial_membership=initial)
    assert model.converged_
    np.testing.assert_allclose(model.membership_.sum(axis=1), 1.0)
    with pytest.raises(ValueError, match="positive mass"):
        FuzzyCMeans(2).fit(x, initial_membership=np.zeros((4, 2)))


def test_fuzzy_cmeans_plus_plus_seeds_observed_points_and_is_deterministic():
    x = np.array([[0.0], [0.1], [0.2], [8.0], [8.1], [8.2]])
    first = FuzzyCMeansPlusPlus(2, random_state=19).fit(x)
    second = FuzzyCMeansPlusPlus(2, random_state=19).fit(x)
    np.testing.assert_array_equal(first.initial_center_indices_, second.initial_center_indices_)
    assert len(set(first.initial_center_indices_.tolist())) == 2
    assert np.isin(first.initial_center_indices_, np.arange(len(x))).all()
    np.testing.assert_allclose(first.membership_.sum(axis=1), 1.0, atol=1e-12)
    assert first.converged_
    assert first.fuzzifier == 2.0


def test_fuzzy_cmeans_plus_plus_matches_independent_kmeans_plus_plus_seed_sequence():
    x = np.array([[0.0], [0.5], [2.0], [7.0], [8.0], [12.0]])
    seed = 23
    rng = np.random.default_rng(seed)
    chosen = [int(rng.integers(len(x)))]
    nearest = np.sum((x - x[chosen[0]]) ** 2, axis=1)
    while len(chosen) < 3:
        candidate = int(rng.choice(len(x), p=nearest / nearest.sum()))
        chosen.append(candidate)
        nearest = np.minimum(nearest, np.sum((x - x[candidate]) ** 2, axis=1))
    actual = FuzzyCMeansPlusPlus(3, random_state=seed)._seed_indices(x)
    np.testing.assert_array_equal(actual, chosen)
