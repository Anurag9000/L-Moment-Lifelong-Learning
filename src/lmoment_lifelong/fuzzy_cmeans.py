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

    def fit(self, values: np.ndarray, *, initial_membership: np.ndarray | None = None) -> FuzzyCMeans:
        x = PAM._validated(values)
        n = len(x)
        if self.n_clusters > n:
            raise ValueError("n_clusters cannot exceed the number of samples")
        if initial_membership is None:
            rng = np.random.default_rng(self.random_state)
            memberships = rng.random((n, self.n_clusters))
            memberships /= memberships.sum(axis=1, keepdims=True)
        else:
            memberships = np.asarray(initial_membership, dtype=float)
            if (memberships.shape != (n, self.n_clusters)
                    or not np.isfinite(memberships).all()
                    or np.any(memberships < 0)):
                raise ValueError("initial_membership must be a finite nonnegative [samples, clusters] matrix")
            row_sums = memberships.sum(axis=1, keepdims=True)
            if np.any(row_sums <= 0):
                raise ValueError("Each initial membership row must have positive mass")
            memberships = memberships / row_sums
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


class FuzzyCMeansPlusPlus(FuzzyCMeans):
    """Fuzzy C-means with K-means++ sampled observation seeding."""

    def _seed_indices(self, values: np.ndarray) -> np.ndarray:
        x = PAM._validated(values)
        if self.n_clusters > len(x):
            raise ValueError("n_clusters cannot exceed the number of samples")
        rng = np.random.default_rng(self.random_state)
        chosen = [int(rng.integers(len(x)))]
        closest_squared = np.sum((x - x[chosen[0]]) ** 2, axis=1)
        while len(chosen) < self.n_clusters:
            total = float(closest_squared.sum())
            if total <= 0 or not np.isfinite(total):
                remaining = np.setdiff1d(np.arange(len(x)), chosen, assume_unique=False)
                candidate = int(rng.choice(remaining))
            else:
                candidate = int(rng.choice(len(x), p=closest_squared / total))
                if candidate in chosen:
                    # Only reachable through floating-point zero-probability
                    # edge cases; sample from the remaining observations.
                    remaining = np.setdiff1d(np.arange(len(x)), chosen, assume_unique=False)
                    candidate = int(rng.choice(remaining))
            chosen.append(candidate)
            distance_squared = np.sum((x - x[candidate]) ** 2, axis=1)
            closest_squared = np.minimum(closest_squared, distance_squared)
        return np.asarray(chosen, dtype=int)

    def fit(self, values: np.ndarray) -> FuzzyCMeansPlusPlus:
        x = PAM._validated(values)
        self.initial_center_indices_ = self._seed_indices(x)
        initial_centers = x[self.initial_center_indices_]
        initial_memberships = self._memberships(
            cdist(x, initial_centers, metric="euclidean"), self.fuzzifier
        )
        super().fit(x, initial_membership=initial_memberships)
        return self
