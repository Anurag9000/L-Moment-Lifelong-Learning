"""Deterministic CLARA sampled-medoid clustering built on the PAM reference."""
from __future__ import annotations

import numpy as np
from scipy.spatial.distance import cdist

from lmoment_lifelong.medoids import PAM


class CLARA:
    """CLARA: fit PAM on repeated samples and score candidates on all training rows.

    Sampling follows the common ``min(n, 40 + 2*k)`` default. Each repeat uses
    an independent deterministic sample; the candidate with minimum full-data
    training dissimilarity is retained. This is a custom implementation.
    """

    def __init__(self, n_clusters: int, *, n_sampling: int | None = None,
                 n_samples: int = 5, random_state: int = 0):
        if n_clusters < 1 or n_samples < 1:
            raise ValueError("n_clusters and n_samples must be positive")
        if n_sampling is not None and n_sampling < n_clusters:
            raise ValueError("n_sampling must be at least n_clusters")
        self.n_clusters = int(n_clusters)
        self.n_sampling = n_sampling
        self.n_samples = int(n_samples)
        self.random_state = int(random_state)

    def fit(self, values: np.ndarray) -> CLARA:
        x = PAM._validated(values)
        n = len(x)
        if self.n_clusters > n:
            raise ValueError("n_clusters cannot exceed the number of samples")
        sample_size = min(n, self.n_sampling or (40 + 2 * self.n_clusters))
        if sample_size < self.n_clusters:
            raise ValueError("sample size cannot be smaller than n_clusters")
        rng = np.random.default_rng(self.random_state)
        best_cost = np.inf
        best_medoids = None
        for _ in range(self.n_samples):
            indices = np.sort(rng.choice(n, size=sample_size, replace=False))
            candidate = indices[PAM(self.n_clusters).fit(x[indices]).medoid_indices_]
            cost = float(cdist(x, x[candidate]).min(axis=1).sum())
            if cost < best_cost:
                best_cost, best_medoids = cost, candidate.copy()
        self.medoid_indices_ = best_medoids
        self.medoids_ = x[best_medoids].copy()
        self.inertia_ = best_cost
        self.n_features_in_ = x.shape[1]
        self.sample_size_ = sample_size
        self.n_samples_ = self.n_samples
        self.converged_ = True
        return self

    def predict(self, values: np.ndarray) -> np.ndarray:
        if not hasattr(self, "medoids_"):
            raise RuntimeError("CLARA must be fitted before predict")
        x = PAM._validated(values)
        if x.shape[1] != self.n_features_in_:
            raise ValueError("Feature dimension differs from fitted data")
        return np.argmin(cdist(x, self.medoids_), axis=1)
