"""Deterministic PAM (BUILD + SWAP) k-medoids clustering.

This is an exact dissimilarity-based medoid partitioner for small and medium
datasets. It keeps observations as representatives and optimizes the sum of
Euclidean distances to the nearest selected medoid. The exhaustive SWAP phase
can be expensive; this implementation is intended for benchmark-sized data.
Tie-breaking follows scikit-learn-extra's PAM helper source at
``da55e27dbbc4c028874ab4f1e1057bd073480ba1``.
"""
from __future__ import annotations

import numpy as np
from scipy.spatial.distance import cdist


class PAM:
    """Partitioning Around Medoids with deterministic BUILD and SWAP phases."""

    def __init__(self, n_clusters: int, *, tolerance: float = 0.0, max_iter: int = 300):
        if n_clusters < 1:
            raise ValueError("n_clusters must be positive")
        if tolerance < 0:
            raise ValueError("tolerance must be nonnegative")
        if max_iter < 0:
            raise ValueError("max_iter must be nonnegative")
        self.n_clusters = int(n_clusters)
        self.tolerance = float(tolerance)
        self.max_iter = int(max_iter)

    @staticmethod
    def _validated(values: np.ndarray) -> np.ndarray:
        x = np.asarray(values, dtype=np.float64)
        if x.ndim != 2 or len(x) == 0 or x.shape[1] == 0:
            raise ValueError("Expected a nonempty 2D feature matrix")
        if not np.isfinite(x).all():
            raise ValueError("PAM inputs must be finite")
        return x

    @staticmethod
    def _assign(distances: np.ndarray, medoids: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        medoid_distances = distances[:, medoids]
        labels = np.argmin(medoid_distances, axis=1)
        nearest = medoid_distances[np.arange(len(distances)), labels]
        return labels, nearest

    def fit(self, values: np.ndarray) -> PAM:
        x = self._validated(values)
        n = len(x)
        if self.n_clusters > n:
            raise ValueError("n_clusters cannot exceed the number of samples")
        distances = cdist(x, x, metric="euclidean")

        # BUILD: select the first medoid with minimum total dissimilarity, then
        # add the candidate giving the largest reduction in current cost.
        first = int(np.argmin(distances.sum(axis=0)))
        medoids = [first]
        nearest = distances[:, first].copy()
        while len(medoids) < self.n_clusters:
            reductions = np.maximum(nearest[:, None] - distances, 0.0).sum(axis=0)
            reductions[np.asarray(medoids, dtype=int)] = -np.inf
            maximum_reduction = reductions.max()
            # scikit-learn-extra's PAM BUILD keeps the last candidate on an
            # exact tie (`cost_change >= cost_change_max`).
            candidate = int(np.flatnonzero(reductions == maximum_reduction)[-1])
            medoids.append(candidate)
            nearest = np.minimum(nearest, distances[:, candidate])

        medoids_array = np.asarray(medoids, dtype=int)
        objective = float(self._assign(distances, medoids_array)[1].sum())
        swaps = 0
        iterations = 0
        converged = False
        for _ in range(self.max_iter):
            best_objective = objective
            best_swap: tuple[int, int] | None = None
            selected = set(medoids_array.tolist())
            for candidate in (index for index in range(n) if index not in selected):
                for medoid_slot in range(self.n_clusters):
                    remaining = np.delete(medoids_array, medoid_slot)
                    other_nearest = (distances[:, remaining].min(axis=1)
                                     if len(remaining) else np.full(n, np.inf))
                    value = float(np.minimum(other_nearest, distances[:, candidate]).sum())
                    if value < best_objective - self.tolerance:
                        best_objective = value
                        best_swap = medoid_slot, candidate
            if best_swap is None:
                converged = True
                break
            medoids_array[best_swap[0]] = best_swap[1]
            objective = best_objective
            swaps += 1
            iterations += 1

        labels, nearest = self._assign(distances, medoids_array)
        self.medoid_indices_ = medoids_array.copy()
        self.medoids_ = x[medoids_array].copy()
        self.labels_ = labels
        self.inertia_ = float(nearest.sum())
        self.n_swaps_ = swaps
        self.converged_ = converged
        self.n_iter_ = iterations
        self.n_features_in_ = x.shape[1]
        return self

    def predict(self, values: np.ndarray) -> np.ndarray:
        if not hasattr(self, "medoids_"):
            raise RuntimeError("PAM must be fitted before predict")
        x = self._validated(values)
        if x.shape[1] != self.n_features_in_:
            raise ValueError("Feature dimension differs from fitted data")
        return np.argmin(cdist(x, self.medoids_, metric="euclidean"), axis=1)
