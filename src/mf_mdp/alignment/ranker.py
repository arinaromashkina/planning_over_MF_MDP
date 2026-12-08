"""Internal-value features and the aligned ranker (H11).

`internal_features` extracts the planner's internal value components for a candidate
set from a U0 ArmState (positive-only fold-in, the paper's update rule — H6 E5 showed
update rules add nothing on real data, so H11 fixes U0 and varies the VALUE).
`AlignedRanker` is a logistic calibration P(y=1 | components) fitted on validation
outcomes only — the "perfectly aligned" upper reference for the decision value of
alignment (design doc sec. 3).
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from mf_mdp.models.response import LogisticResponseModel

FEATURE_NAMES = ("cos", "tau", "delta_s", "eta_term", "log_pop")
COS_IDX, TAU_IDX, DS_IDX, ETA_IDX, POP_IDX = range(5)


def internal_features(st, V: np.ndarray, vnorm: np.ndarray, log_pop: np.ndarray,
                      cand: np.ndarray, eta: float = 1.0) -> np.ndarray:
    """(n_cand, 5) internal value components for candidate item ids `cand`.

    st: U0 ArmState (duck-typed: .u() and .matrices() as in experiments/h6).
    cos = cos(u, v); tau = v'Pv (leverage); delta_s = tau/(1+tau)*(1 - u'v);
    eta_term = 1/(1+|delta_s|) (the eq. (8) alignment factor at eta=1, so the full
    eq. (8) value is cos + eta * eta_term); log_pop = train-window log popularity.
    """
    _, _, P = st.matrices()
    u = st.u()
    Vc = V[cand]
    uTv = Vc @ u
    un = np.linalg.norm(u)
    vn = vnorm[cand]
    cos = np.where((un > 0) & (vn > 0), uTv / np.where(vn == 0.0, 1.0, vn)
                   / max(un, 1e-300), 0.0)
    Z = (P @ Vc.T).T
    tau = np.einsum("ij,ij->i", Vc, Z)
    ds = tau / (1.0 + tau) * (1.0 - uTv)
    eta_term = 1.0 / (1.0 + np.abs(ds))
    return np.column_stack([cos, tau, ds, eta_term * eta, log_pop[cand]])


@dataclass
class AlignedRanker:
    """Logistic calibration of internal components to realized outcomes.

    feature_idx selects the columns of the internal_features matrix used (e.g. all
    five for the full aligned ranker, (COS_IDX,) for the cos-only control). Features
    are z-scored with train statistics so the plain-GD logistic converges.
    """

    feature_idx: tuple[int, ...] = (0, 1, 2, 3, 4)
    l2: float = 1e-3
    lr: float = 0.5
    n_steps: int = 800
    model: LogisticResponseModel = field(init=False, repr=False)
    mean_: np.ndarray | None = field(default=None, init=False)
    std_: np.ndarray | None = field(default=None, init=False)

    def __post_init__(self):
        self.model = LogisticResponseModel(l2=self.l2, lr=self.lr, n_steps=self.n_steps)

    def _prep(self, X: np.ndarray) -> np.ndarray:
        return X[:, self.feature_idx]

    def fit(self, X: np.ndarray, y: np.ndarray) -> "AlignedRanker":
        Xs = self._prep(np.asarray(X, dtype=float))
        self.mean_ = Xs.mean(axis=0)
        self.std_ = np.where(Xs.std(axis=0) == 0.0, 1.0, Xs.std(axis=0))
        self.model.fit((Xs - self.mean_) / self.std_, np.asarray(y, dtype=float))
        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        if self.mean_ is None:
            raise RuntimeError("ranker not fitted")
        Xs = (self._prep(np.asarray(X, dtype=float)) - self.mean_) / self.std_
        return self.model.predict_proba(Xs)
