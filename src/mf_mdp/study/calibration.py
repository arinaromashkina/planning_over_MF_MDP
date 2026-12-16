"""Chronological internal partitions and held-out affine logit calibration."""
from __future__ import annotations

import numpy as np


def chronological_parts(users: np.ndarray, times: np.ndarray, roles: np.ndarray) -> np.ndarray:
    """Split each user's L into fit/stop/cal=70/15/15%; keep timestamp groups whole.

    Codes 0/1/2 denote the internal partitions; V is 3. Other rows stay -1.
    A partition can be empty, which callers must explicitly reject.
    """
    result = np.full(len(users), -1, np.int8)
    result[roles == 2] = 3
    for user in np.unique(users):
        idx = np.flatnonzero((users == user) & (roles == 1))
        if not len(idx):
            continue
        ordered = np.sort(times[idx])
        boundaries = ordered[[int(.70 * len(idx)), int(.85 * len(idx))]]
        result[idx] = np.searchsorted(boundaries, times[idx], side="right")
    return result


def fit_affine_calibrator(logits: np.ndarray, labels: np.ndarray) -> tuple[float, float]:
    """Fit positive slope and intercept on the calibration partition only.

    A tiny fixed penalty anchors toward the identity on small samples. Bounds
    prevent degenerate slopes; no validation outcomes enter this optimization.
    """
    from scipy.optimize import minimize
    z = np.asarray(logits, dtype=np.float64)
    y = np.asarray(labels, dtype=np.float64)
    if z.shape != y.shape or len(np.unique(y)) != 2 or not np.isfinite(z).all():
        raise ValueError("Affine calibration requires finite logits and both labels")

    def objective(theta):
        a = np.exp(theta[0]); b = theta[1]; q = a * z + b
        loss = np.mean(np.logaddexp(0., q) - y * q) + 1e-4 * (theta @ theta)
        p = np.exp(-np.logaddexp(0., -q)); error = p - y
        gradient = np.array([np.mean(error * a * z), np.mean(error)]) + 2e-4 * theta
        return loss, gradient

    fitted = minimize(objective, np.zeros(2), jac=True, method="L-BFGS-B",
                      bounds=[(-3., 3.), (-5., 5.)])
    if not fitted.success:
        raise RuntimeError(f"Calibration optimization failed: {fitted.message}")
    return float(np.exp(fitted.x[0])), float(fitted.x[1])
