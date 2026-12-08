"""K-means (NumPy): kmeans++ seeding + Lloyd iterations. Used by H13 to build
taste clusters over frozen iALS item factors (no sklearn in the project venv)."""

from __future__ import annotations

import numpy as np


def _kmeanspp(X: np.ndarray, K: int, rng: np.random.Generator) -> np.ndarray:
    n = len(X)
    centers = np.empty((K, X.shape[1]))
    centers[0] = X[rng.integers(n)]
    d2 = np.sum((X - centers[0]) ** 2, axis=1)
    for k in range(1, K):
        probs = d2 / d2.sum() if d2.sum() > 0 else np.full(n, 1.0 / n)
        centers[k] = X[rng.choice(n, p=probs)]
        d2 = np.minimum(d2, np.sum((X - centers[k]) ** 2, axis=1))
    return centers


def kmeans(X: np.ndarray, K: int, seed: int = 0, n_iter: int = 20) -> tuple[np.ndarray, np.ndarray]:
    """Lloyd's k-means with kmeans++ init. Returns (labels (n,), centers (K, d)).

    Iterates until assignments stop changing (or n_iter). Empty clusters are
    re-seeded to the point farthest from its assigned center.
    """
    X = np.asarray(X, dtype=float)
    rng = np.random.default_rng(seed)
    centers = _kmeanspp(X, K, rng)
    labels = np.full(len(X), -1, dtype=np.int64)
    for _ in range(n_iter):
        d2 = ((X[:, None, :] - centers[None, :, :]) ** 2).sum(axis=2)
        new_labels = d2.argmin(axis=1)
        if (new_labels == labels).all():
            break
        labels = new_labels
        for k in range(K):
            m = labels == k
            if m.sum() == 0:
                far = ((X - centers[labels]) ** 2).sum(axis=1)
                centers[k] = X[int(np.argmax(far))]
            else:
                centers[k] = X[m].mean(axis=0)
    return labels, centers
