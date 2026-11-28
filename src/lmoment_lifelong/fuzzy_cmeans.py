"""Fuzzy C-means objective and alternating updates (Bezdek-style reference)."""
from __future__ import annotations

import numpy as np
from scipy.spatial.distance import cdist

from lmoment_lifelong.medoids import PAM


class FuzzyCMeans:
    """Minimize sum_ij u_ij**m * ||x_j-v_i||**2 for fixed cluster count."""

    def __init__(self, n_clusters: int, *, fuzzifier: float = 2.0,
                 max_iter: int = 300, tolerance: float = 1e-5,
                 random_state: int = 0):
        if n_clusters < 2:
            raise ValueError("n_clusters must be at least two")
        if fuzzifier <= 1:
            raise ValueError("fuzzifier must be greater than one")
        if max_iter < 1 or tolerance <= 0:
            raise ValueError("max_iter and tolerance must be positive")
        self.n_clusters = int(n_clusters)
        self.fuzzifier = float(fuzzifier)
        self.max_iter = int(max_iter)
        self.tolerance = float(tolerance)
        self.random_state = int(random_state)

    @staticmethod
    def _memberships(distances: np.ndarray, fuzzifier: float) -> np.ndarray:
        # Memberships are normalized over clusters independently per row.
        zero = distances <= np.finfo(float).eps
        has_zero = zero.any(axis=1)
        membership = np.zeros_like(distances, dtype=float)
        if np.any(has_zero):
            exact = zero[has_zero].astype(float)
            membership[has_zero] = exact / exact.sum(axis=1, keepdims=True)
        nonzero_rows = ~has_zero
        if np.any(nonzero_rows):
            power = -2.0 / (fuzzifier - 1.0)
            logs = power * np.log(np.maximum(distances[nonzero_rows], np.finfo(float).tiny))
            logs -= logs.max(axis=1, keepdims=True)
            weights = np.exp(logs)
            membership[nonzero_rows] = weights / weights.sum(axis=1, keepdims=True)
        return membership

    def fit(self, values: np.ndarray) -> FuzzyCMeans:
        x = PAM._validated(values)
        n = len(x)
        if self.n_clusters > n:
            raise ValueError("n_clusters cannot exceed the number of samples")
        rng = np.random.default_rng(self.random_state)
        memberships = rng.random((n, self.n_clusters))
        memberships /= memberships.sum(axis=1, keepdims=True)
        objective_history = []
        converged = False
        for iteration in range(1, self.max_iter + 1):
            weighted = memberships ** self.fuzzifier
            centers = (weighted.T @ x) / weighted.sum(axis=0)[:, None]
            distances = cdist(x, centers, metric="euclidean")
            updated = self._memberships(distances, self.fuzzifier)
            objective = float(np.sum((updated ** self.fuzzifier) * distances**2))
            objective_history.append(objective)
            change = float(np.max(np.abs(updated - memberships)))
            memberships = updated
            if change <= self.tolerance:
                converged = True
                break
        weighted = memberships ** self.fuzzifier
        centers = (weighted.T @ x) / weighted.sum(axis=0)[:, None]
        distances = cdist(x, centers, metric="euclidean")
        objective = float(np.sum((memberships ** self.fuzzifier) * distances**2))
        self.cluster_centers_ = centers
        self.membership_ = memberships
        self.labels_ = memberships.argmax(axis=1)
        self.objective_history_ = np.asarray(objective_history + [objective])
        self.objective_ = objective
        self.n_iter_ = iteration
        self.converged_ = converged
        self.n_features_in_ = x.shape[1]
        return self

    def predict_proba(self, values: np.ndarray) -> np.ndarray:
        if not hasattr(self, "cluster_centers_"):
            raise RuntimeError("FuzzyCMeans must be fitted before prediction")
        x = PAM._validated(values)
        if x.shape[1] != self.n_features_in_:
            raise ValueError("Feature dimension differs from fitted data")
        distances = cdist(x, self.cluster_centers_, metric="euclidean")
        return self._memberships(distances, self.fuzzifier)

    def predict(self, values: np.ndarray) -> np.ndarray:
        return self.predict_proba(values).argmax(axis=1)
