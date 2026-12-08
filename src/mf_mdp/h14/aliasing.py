"""E14-0: analytic aliasing demonstration on Env-F logs.

Find pairs of users whose MF posteriors nearly coincide, cos(u1, u2) >= 1 - eps,
while their TRUE states (satiation) differ; then check whether the oracle-greedy
first action differs across the pair. In the stationary arm (no satiation) the
mismatch rate must be ~0 — that is the measurement control.

This is the experimental face of Prop 1/2 (design doc §1, §3 E14-0): the MF
state cannot separate histories whose optimal actions differ, so any MF-measurable
policy loses >= delta/2 on such pairs (Prop 2), and no search budget fixes it
(Prop 3).
"""

from __future__ import annotations

import numpy as np


def find_aliasing_pairs(U: np.ndarray, S: np.ndarray, cos_eps: float = 5e-4,
                        sat_min_gap: float = 0.3) -> np.ndarray:
    """Pairs (i, j) with near-identical MF states but different true satiation.

    U: (n, d) user vectors; S: (n, C) true satiation at the same checkpoint.
    """
    n = U.shape[0]
    Un = U / np.maximum(np.linalg.norm(U, axis=1, keepdims=True), 1e-9)
    sim = Un @ Un.T
    np.fill_diagonal(sim, 0.0)
    ii, jj = np.where(sim >= 1.0 - cos_eps)
    mask = ii < jj
    ii, jj = ii[mask], jj[mask]
    if len(ii) == 0:
        return np.empty((0, 2), dtype=np.int64)
    gap = np.abs(S[ii] - S[jj]).max(axis=1)
    keep = gap >= sat_min_gap
    return np.stack([ii[keep], jj[keep]], axis=1)


def oracle_action_mismatch(env, T: np.ndarray, S: np.ndarray,
                           pairs: np.ndarray) -> tuple[float, np.ndarray]:
    """Fraction of pairs where oracle-greedy's first action differs; per-pair delta.

    delta (Prop 2's gap proxy) = |best_a1 rbar(a1) - rbar(a2)| on the shared pool
    of both users' candidates — the immediate-reward version of the value gap.
    """
    if len(pairs) == 0:
        return 0.0, np.empty(0)
    mism, deltas = 0, []
    for i, j in pairs:
        pool = np.union1d(
            env.behavior_candidates(T[i : i + 1], S[i : i + 1])[0],
            env.behavior_candidates(T[j : j + 1], S[j : j + 1])[0],
        )
        v1 = env.expected_reward_pool(T[i : i + 1], S[i : i + 1], pool[None, :])[0]
        v2 = env.expected_reward_pool(T[j : j + 1], S[j : j + 1], pool[None, :])[0]
        a1, a2 = int(np.argmax(v1)), int(np.argmax(v2))
        if a1 != a2:
            mism += 1
            deltas.append(abs(float(v1[a1] - v2[a1])) + abs(float(v2[a2] - v1[a2])))
    return mism / len(pairs), np.asarray(deltas)
