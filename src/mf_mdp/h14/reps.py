"""H14 representation ladder: what state does the planner see?

State components (each rep combines a subset):

- mf    : MFStateData(P, u) — iALS posterior over ENGAGED items only (paper
          semantics); transition = exact re-fold (alpha_w=alpha, beta_w=1+alpha),
          skip = self-loop.
- fat   : FatigueState(counts, t_since) — exp-decayed per-category consumption
          counts (engage boosts only) + time since last event per category;
          transition is analytic with the ESTIMATED tau_hat (truth unknown).
- rec   : RecencyState — raw last-K category window; aggregated to
          (weighted hist, min age) on demand.
- gru   : GRUState(z) — torch GRUCell over events [e_a, y, log1p dt]; the cell is
          trained from logs (world.py) and frozen at planning time.

Reps: mf | mf_recency | mf_fatigue | mf_gru | gru_only.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from mf_mdp.mdp import MFState, fold_in_general


@dataclass
class MFStateData:
    P: np.ndarray  # (d, d)
    u: np.ndarray  # (d,)
    alpha: float = 1.0

    def copy(self) -> "MFStateData":
        return MFStateData(self.P.copy(), self.u.copy(), self.alpha)


@dataclass
class FatigueState:
    counts: np.ndarray  # (C,)
    t_since: np.ndarray  # (C,)

    def copy(self) -> "FatigueState":
        return FatigueState(self.counts.copy(), self.t_since.copy())


@dataclass
class RecencyState:
    hist: np.ndarray  # (K, C) one-hot rows; index K-1 = most recent
    ages: np.ndarray  # (K, C) age of the slot's event per category (inf if none)

    def copy(self) -> "RecencyState":
        return RecencyState(self.hist.copy(), self.ages.copy())


@dataclass
class GRUState:
    z: np.ndarray  # (h,)

    def copy(self) -> "GRUState":
        return GRUState(self.z.copy())


@dataclass
class RepState:
    mf: MFStateData | None = None
    fat: FatigueState | None = None
    rec: RecencyState | None = None
    gru: GRUState | None = None

    def copy(self) -> "RepState":
        return RepState(
            mf=self.mf.copy() if self.mf else None,
            fat=self.fat.copy() if self.fat else None,
            rec=self.rec.copy() if self.rec else None,
            gru=self.gru.copy() if self.gru else None,
        )


class Rep:
    """One row of the ladder: state construction + transition."""

    KINDS = ("mf", "mf_recency", "mf_fatigue", "mf_gru", "gru_only")

    def __init__(self, kind: str, n_categories: int = 0, tau_hat: float = 3.0,
                 max_age: float = 10.0, recency_k: int = 10,
                 gru_cell: object | None = None, ials_alpha: float = 1.0):
        if kind not in self.KINDS:
            raise ValueError(f"unknown rep kind: {kind}")
        self.kind = kind
        self.n_categories = n_categories
        self.tau_hat = tau_hat
        self.max_age = max_age
        self.recency_k = recency_k
        self.gru_cell = gru_cell
        self.ials_alpha = ials_alpha
        self.use_mf = kind in ("mf", "mf_recency", "mf_fatigue", "mf_gru")
        self.use_fat = kind == "mf_fatigue"
        self.use_rec = kind == "mf_recency"
        self.use_gru = kind in ("mf_gru", "gru_only")

    # ---- fatigue primitives --------------------------------------------

    def _fat_update(self, fat: FatigueState, cat: int, engaged: bool,
                    dt: float) -> FatigueState:
        counts = fat.counts * np.exp(-dt / self.tau_hat)
        t_since = np.minimum(fat.t_since + dt, self.max_age)
        if engaged:
            counts[cat] += 1.0
            t_since[cat] = 0.0
        return FatigueState(counts, t_since)

    def _rec_update(self, rec: RecencyState, cat: int, dt: float) -> RecencyState:
        K, C = self.recency_k, self.n_categories
        hist = np.zeros((K, C))
        ages = np.full((K, C), np.inf)
        hist[:-1] = rec.hist[1:]
        ages[:-1] = rec.ages[1:] + dt  # inf stays inf
        hist[-1, cat] = 1.0
        ages[-1, cat] = 0.0
        return RecencyState(hist, ages)

    def recency_aggregate(self, rec: RecencyState) -> FatigueState:
        """(weighted hist over window, min age per category) -> FatigueState-shaped view."""
        K = self.recency_k
        w = (np.arange(K) + 1.0) / K  # oldest -> newest weights
        with np.errstate(invalid="ignore"):
            ages_min = rec.ages.min(axis=0)
        ages_min = np.where(np.isfinite(ages_min), ages_min, self.max_age)
        return FatigueState((rec.hist * w[:, None]).sum(axis=0), ages_min)

    # ---- init / transition ------------------------------------------------

    def init_state(self, items: np.ndarray, cats: np.ndarray, y: np.ndarray,
                   dt: np.ndarray, V: np.ndarray, ials_A0: np.ndarray) -> RepState:
        st = RepState()
        if self.use_mf:
            engaged_items = np.asarray(items[y == 1], dtype=np.int64)
            st.mf = self._mf_init(V, ials_A0, engaged_items)
        if self.use_fat:
            fat = FatigueState(np.zeros(self.n_categories),
                               np.full(self.n_categories, self.max_age))
            for it, c, yy, d in zip(items, cats, y, dt):
                fat = self._fat_update(fat, int(c), bool(yy), float(d))
            st.fat = fat
        if self.use_rec:
            rec = RecencyState(np.zeros((self.recency_k, self.n_categories)),
                               np.full((self.recency_k, self.n_categories), np.inf))
            for it, c, yy, d in zip(items, cats, y, dt):
                rec = self._rec_update(rec, int(c), float(d))
            st.rec = rec
        if self.use_gru:
            z = self.gru_cell.zero_state()
            for it, yy, d in zip(items, y, dt):
                z = self.gru_cell.step(z, V[int(it)], float(yy), float(d))
            st.gru = GRUState(z)
        return st

    def transition(self, st: RepState, item: int, cat: int, engaged: bool,
                   dt: float, V: np.ndarray) -> RepState:
        out = RepState()
        if self.use_mf:
            if engaged:
                mf_state = MFState(P=st.mf.P, u=st.mf.u, consumed=())
                P2, u2, _ = fold_in_general(mf_state, V[item],
                                            alpha_w=self.ials_alpha,
                                            beta_w=1.0 + self.ials_alpha)
                out.mf = MFStateData(P2, u2, self.ials_alpha)
            else:
                out.mf = st.mf
        if self.use_fat:
            out.fat = self._fat_update(st.fat, cat, engaged, dt)
        if self.use_rec:
            out.rec = self._rec_update(st.rec, cat, dt)
        if self.use_gru:
            out.gru = GRUState(self.gru_cell.step(st.gru.z, V[item], float(engaged), dt))
        return out

    def _mf_init(self, V: np.ndarray, ials_A0: np.ndarray,
                 engaged_items: np.ndarray) -> MFStateData:
        d = V.shape[1]
        A = ials_A0.copy()
        b = np.zeros(d)
        if len(engaged_items) > 0:
            Vh = V[engaged_items]
            A = A + self.ials_alpha * (Vh.T @ Vh)
            b = (1.0 + self.ials_alpha) * Vh.sum(axis=0)
        return MFStateData(P=np.linalg.inv(A), u=np.linalg.solve(A, b),
                           alpha=self.ials_alpha)
