"""CLARANS randomized-neighbor search for k-medoids partitions."""
from __future__ import annotations

import math

import numpy as np
from scipy.spatial.distance import cdist

from lmoment_lifelong.medoids import PAM


class CLARANS:
    """Search randomized one-medoid/one-nonmedoid neighbors (Ng and Han, 1994).

    Defaults follow the paper's suggested ``numlocal=2`` and
    ``maxneighbor=max(250, 1.25% * k * (n-k))``, capped by neighborhood size.
    """

    def __init__(self, n_clusters: int, *, num_local: int = 2,
                 max_neighbors: int | None = None, random_state: int = 0):
        if n_clusters < 1 or num_local < 1:
            raise ValueError("n_clusters and num_local must be positive")
        if max_neighbors is not None and max_neighbors < 1:
            raise ValueError("max_neighbors must be positive")
        self.n_clusters = int(n_clusters)
        self.num_local = int(num_local)
        self.max_neighbors = max_neighbors
        self.random_state = int(random_state)

    @staticmethod
    def _cost(x: np.ndarray, medoids: np.ndarray) -> float:
        return float(cdist(x, x[medoids], metric="euclidean").min(axis=1).sum())

    def fit(self, values: np.ndarray) -> CLARANS:
        x = PAM._validated(values)
        n = len(x)
        k = self.n_clusters
        if k > n:
            raise ValueError("n_clusters cannot exceed the number of samples")
        neighborhood_size = k * (n - k)
        if neighborhood_size == 0:
            max_neighbors = 0
        elif self.max_neighbors is None:
            suggested = max(250, math.ceil(0.0125 * neighborhood_size))
            max_neighbors = min(neighborhood_size, suggested)
        else:
            max_neighbors = min(neighborhood_size, self.max_neighbors)

        rng = np.random.default_rng(self.random_state)
        best_medoids: np.ndarray | None = None
        best_cost = np.inf
        examined_total = 0
        local_minima = 0
        for _ in range(self.num_local):
            current = np.sort(rng.choice(n, size=k, replace=False))
            current_cost = self._cost(x, current)
            examined = 0
            while examined < max_neighbors:
                slot = int(rng.integers(k))
                selected = set(current.tolist())
                nonmedoids = np.fromiter(
                    (i for i in range(n) if i not in selected), dtype=int, count=n-k
                )
                candidate = int(rng.choice(nonmedoids))
                proposal = current.copy()
                proposal[slot] = candidate
                proposal_cost = self._cost(x, proposal)
                examined += 1
                examined_total += 1
                if proposal_cost < current_cost:
                    current, current_cost = proposal, proposal_cost
                    examined = 0
            local_minima += 1
            if current_cost < best_cost:
                best_medoids, best_cost = current.copy(), current_cost

        assert best_medoids is not None
        self.medoid_indices_ = best_medoids
        self.medoids_ = x[best_medoids].copy()
        self.inertia_ = best_cost
        self.n_features_in_ = x.shape[1]
        self.max_neighbors_ = max_neighbors
        self.neighbors_examined_ = examined_total
        self.local_minima_ = local_minima
        self.converged_ = True
        return self

    def predict(self, values: np.ndarray) -> np.ndarray:
        if not hasattr(self, "medoids_"):
            raise RuntimeError("CLARANS must be fitted before predict")
        x = PAM._validated(values)
        if x.shape[1] != self.n_features_in_:
            raise ValueError("Feature dimension differs from fitted data")
        return np.argmin(cdist(x, self.medoids_, metric="euclidean"), axis=1)
