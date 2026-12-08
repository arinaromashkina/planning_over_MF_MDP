"""Candidate-level alignment metrics (H11): rank correlation / AUC between internal
planner values and realized outcomes. NumPy-only (no scipy in the project venv).
"""

from __future__ import annotations

import numpy as np

from mf_mdp.models.response import roc_auc


def midranks(x: np.ndarray) -> np.ndarray:
    """1-based average ranks; tied values share the mean of their ranks."""
    x = np.asarray(x, dtype=float)
    n = len(x)
    order = np.argsort(x, kind="stable")
    ranks = np.empty(n, dtype=float)
    ranks[order] = np.arange(1, n + 1)
    sx = x[order]
    i = 0
    while i < n:
        j = i
        while j + 1 < n and sx[j + 1] == sx[i]:
            j += 1
        if j > i:
            ranks[order[i:j + 1]] = (i + 1 + j + 1) / 2.0
        i = j + 1
    return ranks


def spearman(x: np.ndarray, y: np.ndarray) -> float:
    """Spearman rank correlation via midranks; NaN when either side is constant."""
    rx, ry = midranks(x), midranks(y)
    rx = rx - rx.mean()
    ry = ry - ry.mean()
    denom = float(np.sqrt((rx @ rx) * (ry @ ry)))
    if denom == 0.0:
        return float("nan")
    return float(rx @ ry / denom)


def auc(y: np.ndarray, s: np.ndarray) -> float:
    """Mann-Whitney AUC of score s for binary label y; NaN if a class is absent."""
    return roc_auc(np.asarray(y), np.asarray(s, dtype=float))
