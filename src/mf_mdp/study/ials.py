"""Exact replacement of (confidence, preference), following ials_fold_in.pdf.

FactorSpace owns immutable factors, row order and regularization. A State owns
the sparse pair ledger: P and u alone do not identify previous pair parameters.
The legacy additive-observation transition lives in mf_mdp.mdp, not here.
"""
from __future__ import annotations

from dataclasses import dataclass
from hashlib import sha256
from types import MappingProxyType
from typing import Mapping

import numpy as np


def readonly(x: np.ndarray) -> np.ndarray:
    x = np.array(x, copy=True)
    x.flags.writeable = False
    return x


@dataclass(frozen=True)
class Pair:
    c: float
    p: float

    def __post_init__(self) -> None:
        if not np.isfinite(self.c) or self.c < 0 or self.p not in (0, 1):
            raise ValueError("Pairs require finite nonnegative confidence and binary preference")


@dataclass(frozen=True)
class State:
    P: np.ndarray
    u: np.ndarray
    pairs: Mapping[int, Pair]
    space_id: str
    background: float
    version: str
    rebuild_reason: str | None = None
    rank1_safe: bool = True


@dataclass(frozen=True)
class Preview:
    parent_version: str
    space_id: str
    item: int
    old_pair: Pair
    new_pair: Pair
    delta: float
    kappa: float
    z: np.ndarray
    leverage: float
    raw_score: float
    denominator: float
    step_scale: float
    self_shift: float


@dataclass(frozen=True)
class Confidence:
    scheme: str = "C3"
    alpha: float = 4.0
    strength_mean: float = 1.0

    def __post_init__(self) -> None:
        if self.scheme not in ("C0", "C1", "C2", "C3", "C3-bin", "C4"):
            raise ValueError("Unknown confidence scheme")
        if not np.isfinite(self.alpha) or self.alpha < 0:
            raise ValueError("alpha must be finite and nonnegative")
        if not np.isfinite(self.strength_mean) or self.strength_mean <= 0:
            raise ValueError("strength_mean must be fitted on F and positive")

    @property
    def background(self) -> float:
        return 0.0 if self.scheme == "C0" else 1.0

    def pair(self, count: int, strength_sum: float = 0.0) -> Pair:
        if count < 0 or not np.isfinite(strength_sum) or strength_sum < 0:
            raise ValueError("Invalid count or strength")
        p = float(count > 0)
        c = {"C0": p, "C1": 1., "C2": 1. + p,
             "C3": 1. + self.alpha * count,
             "C3-bin": 1. + self.alpha * p,
             "C4": 1. + self.alpha * strength_sum / self.strength_mean}[self.scheme]
        return Pair(c, p)

    def positive(self, old: Pair, normalized_strength: float = 1.) -> Pair:
        """A hypothetical positive uses strength 1, never a future label."""
        if normalized_strength < 0 or not np.isfinite(normalized_strength):
            raise ValueError("Invalid strength")
        if self.scheme in ("C0", "C1"):
            return Pair(1., 1.)
        if self.scheme == "C2":
            return Pair(2., 1.)
        if self.scheme == "C3-bin":
            return Pair(1. + self.alpha, 1.)
        increment = self.alpha * (normalized_strength if self.scheme == "C4" else 1.)
        return Pair(old.c + increment, 1.)


class FactorSpace:
    def __init__(self, V: np.ndarray, lam: float, item_keys: np.ndarray | None = None):
        if np.asarray(V).ndim != 2 or not np.isfinite(V).all() or lam <= 0 or not np.isfinite(lam):
            raise ValueError("Finite matrix and positive regularization required")
        self.V = readonly(np.asarray(V, dtype=np.float64))
        self.lam = float(lam)
        self.gram = readonly(self.V.T @ self.V)
        keys = np.arange(len(V)) if item_keys is None else np.asarray(item_keys)
        if len(keys) != len(V) or len(np.unique(keys)) != len(keys):
            raise ValueError("Item keys must be unique and aligned")
        self.item_keys = readonly(keys)
        self.id = sha256(self.V.tobytes() + keys.tobytes() + repr(lam).encode()).hexdigest()
        self._constant_P: np.ndarray | None = None
        self._constant_Z: np.ndarray | None = None
        self._constant_safe = True

    def _check(self, state: State) -> None:
        if state.space_id != self.id:
            raise ValueError("Stale factors, item order, or regularization")

    def _state(self, P: np.ndarray, u: np.ndarray, pairs: Mapping[int, Pair],
               background: float, reason: str | None = None, rank1_safe: bool = True) -> State:
        clean = {int(i): q for i, q in pairs.items() if q != Pair(background, 0.)}
        h = sha256(self.id.encode() + repr(background).encode())
        h.update(repr(sorted((i, q.c, q.p) for i, q in clean.items())).encode())
        h.update(P.tobytes()); h.update(u.tobytes())
        return State(readonly(P), readonly(u), MappingProxyType(clean), self.id,
                     background, h.hexdigest(), reason, rank1_safe)

    def initialize(self, pairs: Mapping[int, Pair], background: float = 1.,
                   reason: str | None = None) -> State:
        if not np.isfinite(background) or background < 0:
            raise ValueError("Invalid background")
        d = self.V.shape[1]
        A = self.lam * np.eye(d) + background * self.gram
        b = np.zeros(d)
        if pairs:
            indices = np.array(list(pairs), dtype=int)
            if np.any(indices < 0) or np.any(indices >= len(self.V)):
                raise ValueError("Unknown item")
            W = self.V[indices]
            cs = np.array([pairs[i].c for i in indices])
            ps = np.array([pairs[i].p for i in indices])
            A += W.T @ ((cs - background)[:, None] * W)
            b = W.T @ (cs * ps)
        # A long update chain cannot recover precision already lost in a nearly
        # singular initial system. Such states use the full solve on every commit.
        rank1_safe = bool(np.linalg.cond(A) < 1e8)
        if not rank1_safe:
            c = np.full(len(self.V), background); p = np.zeros(len(self.V))
            for i, pair in pairs.items(): c[i], p[i] = pair.c, pair.p
            A = self.lam * np.eye(d); b = np.zeros(d)
            for start in range(0, len(self.V), 4096):
                W = self.V[start:start+4096]; cs = c[start:start+4096]; ps = p[start:start+4096]
                A += W.T @ (cs[:,None] * W); b += W.T @ (cs * ps)
            reason = reason or "ill_conditioned_full_solve"
        P = np.linalg.solve(A, np.eye(d))
        return self._state(P, np.linalg.solve(A, b), pairs, background, reason, rank1_safe)

    def from_history(self, items: np.ndarray, config: Confidence,
                     strengths: np.ndarray | None = None) -> State:
        items = np.asarray(items, dtype=int)
        strength = np.ones(len(items)) * config.strength_mean if strengths is None else np.asarray(strengths)
        if strength.shape != items.shape:
            raise ValueError("Strengths must match events")
        strength = np.where(np.isnan(strength), config.strength_mean, strength)
        unique, inv, counts = np.unique(items, return_inverse=True, return_counts=True)
        sums = np.bincount(inv, weights=strength, minlength=len(unique))
        pairs = {int(i): config.pair(int(n), float(x)) for i, n, x in zip(unique, counts, sums)}
        if config.scheme == "C1":
            P, Z = self.constant_cache()
            if not self._constant_safe:
                return self.initialize(pairs, 1., "ill_conditioned_constant_cache")
            return self._state(P, Z[unique].sum(axis=0), pairs, 1.)
        return self.initialize(pairs, config.background)

    def constant_cache(self) -> tuple[np.ndarray, np.ndarray]:
        """Only valid for background=1 and every full confidence exactly 1."""
        if self._constant_P is None:
            self._constant_safe = bool(np.linalg.cond(self.gram + self.lam * np.eye(self.V.shape[1])) < 1e8)
            self._constant_P = readonly(np.linalg.solve(
                self.gram + self.lam * np.eye(self.V.shape[1]), np.eye(self.V.shape[1])))
            self._constant_Z = readonly(self.V @ self._constant_P.T)
        return self._constant_P, self._constant_Z

    def preview(self, state: State, item: int, new_pair: Pair) -> Preview:
        self._check(state)
        if not 0 <= item < len(self.V):
            raise ValueError("Unknown item")
        old = state.pairs.get(item, Pair(state.background, 0.))
        delta, kappa = new_pair.c - old.c, new_pair.c * new_pair.p - old.c * old.p
        v = self.V[item]
        z = state.P @ v
        l, m = float(v @ z), float(state.u @ v)
        D = 1. + delta * l
        w = (kappa - delta * m) / D if np.isfinite(D) and D > 1e-12 else float("nan")
        shift = l * w
        if not state.rank1_safe:
            pairs = dict(state.pairs); pairs[item] = new_pair
            child = self.initialize(pairs, state.background, "ill_conditioned_preview")
            shift = float(v @ (child.u - state.u))
        return Preview(state.version, self.id, item, old, new_pair, delta, kappa,
                       readonly(z), l, m, D, w, shift)

    def commit(self, state: State, preview: Preview) -> State:
        self._check(state)
        if preview.parent_version != state.version or preview.space_id != self.id:
            raise ValueError("Preview does not belong to this parent/factor space")
        pairs = dict(state.pairs)
        pairs[preview.item] = preview.new_pair
        if not state.rank1_safe:
            return self.initialize(pairs, state.background, "ill_conditioned_parent")
        if not np.isfinite(preview.step_scale) or preview.denominator <= 1e-12:
            return self.initialize(pairs, state.background, "unsafe_denominator")
        if preview.denominator > 1e8:
            return self.initialize(pairs, state.background, "large_update_cancellation")
        P = state.P - preview.delta * np.outer(preview.z, preview.z) / preview.denominator
        u = state.u + preview.step_scale * preview.z
        if not np.isfinite(P).all() or not np.isfinite(u).all():
            return self.initialize(pairs, state.background, "nonfinite_rank1")
        # A downdate is the numerically hazardous case; do not clamp its denominator.
        if preview.delta < 0:
            try:
                np.linalg.cholesky(P)
            except np.linalg.LinAlgError:
                return self.initialize(pairs, state.background, "lost_positive_definiteness")
        return self._state(P, u, pairs, state.background, rank1_safe=state.rank1_safe)

    def score_many(self, state: State, items: np.ndarray, config: Confidence,
                   block_size: int = 256) -> dict[str, np.ndarray]:
        self._check(state)
        if block_size < 1:
            raise ValueError("Positive block size required")
        items = np.asarray(items, dtype=int)
        values = {key: [] for key in ("dot", "cos", "leverage", "self_shift")}
        for start in range(0, len(items), block_size):
            ids = items[start:start + block_size]
            W = self.V[ids]
            m = W @ state.u
            l = np.einsum("ij,ij->i", W @ state.P, W)
            denom_norm = np.linalg.norm(W, axis=1) * np.linalg.norm(state.u)
            cos = np.divide(m, denom_norm, out=np.zeros_like(m), where=denom_norm > 0)
            old = [state.pairs.get(int(i), Pair(state.background, 0.)) for i in ids]
            new = [config.positive(q) for q in old]
            delta = np.array([a.c - b.c for a, b in zip(new, old)])
            kappa = np.array([a.c * a.p - b.c * b.p for a, b in zip(new, old)])
            D = 1. + delta * l
            if np.any(D <= 1e-12) or not np.isfinite(D).all():
                raise ArithmeticError("Unsafe preview; rebuild the state")
            shift = l * (kappa - delta * m) / D
            if not state.rank1_safe:
                # The fast path is deliberately excluded in this regime.
                shift = np.array([self.preview(state, int(i), pair).self_shift for i, pair in zip(ids, new)])
            for key, x in zip(values, (m, cos, l, shift)):
                values[key].append(x)
        return {key: np.concatenate(xs) if xs else np.empty(0) for key, xs in values.items()}


def train_count_ials(pairs: np.ndarray, n_users: int, n_items: int, dim: int = 64,
                     alpha: float = 4., lam: float = .1, iterations: int = 15,
                     seed: int = 17) -> tuple[np.ndarray, np.ndarray]:
    """C3 training: aggregate repeats before adding the baseline to the RHS.

    In particular, n repeats contribute (1+alpha*n)*v, not n*(1+alpha)*v.
    """
    pairs = np.asarray(pairs, dtype=int).reshape(-1, 2)
    unique, counts = np.unique(pairs, axis=0, return_counts=True)
    groups = []
    for axis, size in ((0, n_users), (1, n_items)):
        order = np.argsort(unique[:, axis], kind="stable")
        lengths = np.bincount(unique[:, axis], minlength=size)
        groups.append(np.split(order, np.cumsum(lengths)[:-1]))
    rng = np.random.default_rng(seed)
    U = rng.normal(0, .05, (n_users, dim)); V = rng.normal(0, .05, (n_items, dim))
    for _ in range(iterations):
        for axis, X, Y, gr in ((0, U, V, groups[0]), (1, V, U, groups[1])):
            A0 = Y.T @ Y + lam * np.eye(dim)
            for i, rows in enumerate(gr):
                W = Y[unique[rows, 1 - axis]]
                weights = alpha * counts[rows]
                A = A0 + W.T @ (weights[:, None] * W)
                b = W.T @ (1. + weights)
                X[i] = np.linalg.solve(A, b) if len(rows) else 0.
    return U, V
