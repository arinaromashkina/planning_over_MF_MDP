"""H6 — dynamic user-embedding update rules: response-aware, recency-weighted ALS fold-in.

Design doc: docs/H6_DYNAMIC_POSITIVE_NEGATIVE_MF_DESIGN.md (workspace root).

Baseline U0 is the paper fold-in (`mf.user_state`): positive-only, recency-blind,
    A = lam*I + V'V + alpha * sum_{i in H+} v_i v_i',   b = (1+alpha) * sum_{i in H+} v_i,
    u = A^{-1} b.
All H6 arms share the FROZEN item factors V and the time-invariant catalog prior
A_base = lam*I + V'V (the paper's all-items baseline confidence). Recency weights are
exponential, w_tj = exp(-decay * (t - t_j)), applied ONLY to observed events — the
catalog prior never decays. Per-event precision/b contributions keep the paper's
confidence convention c = 1 + alpha:

    exposed, y=1 :  dB = alpha * w * v v',  db = (1+alpha) * w * v
    exposed, y=0 :  dB = neg_extra * w * v v',  db = 0        (U2 only; neg_extra defaults to alpha)
    unexposed    :  nothing — a non-interaction is NEVER a negative signal (doc sec. 2).

Arms (doc sec. 5):
    U0  positive-only, no decay              -> exactly `mf.user_state`
    U1  positive-only + fixed recency decay
    U2  exposure-aware signed fold-in: every SHOWN item enters A; b takes positives only
    U3  dual channel: u_eff = normalize(alpha_plus * u+ - alpha_minus * u-), where u+ is
        the fold-in over observed positives and u- the fold-in over observed negatives
        (each channel applies the positive rule to its own event stream in the shared
        item-factor space); the planner state carries P from the positive channel
    U4  U3 with (decay, alpha_plus, alpha_minus) selected on train/validation users only
        (selection lives in the experiment runner, not here)

Consistency: `DynamicUserTracker` maintains online sufficient statistics (decay-rescale
plus rank-one adds, O(d^2) per event) AND the raw event log; `state(t)` recomputes
exactly from the log, `online_state(t)` uses the accumulators. Both paths are exposed
so tests can assert they agree; experiment runners use the batch-exact `state(t)`.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from mf_mdp.mdp import MFState
from mf_mdp.mf import IALSConfig


@dataclass(frozen=True)
class DynamicFoldInConfig:
    """Update-rule hyperparameters (all arms share the same IALSConfig for V)."""

    kind: str = "U0"  # U0 | U1 | U2 | U3
    decay: float = 0.0  # lambda in w = exp(-lambda * age); 0.0 -> time-invariant
    neg_extra: float | None = None  # U2 confidence extra for y=0 beyond c=1 baseline;
    # None -> ials.alpha (an observed skip weighs as much as an observed click);
    # 0.0 -> U2 coincides with U0/U1 (documented equality control)
    alpha_plus: float = 1.0  # U3 weight of the positive channel
    alpha_minus: float = 1.0  # U3 weight of the negative channel

    def __post_init__(self) -> None:
        if self.kind not in ("U0", "U1", "U2", "U3"):
            raise ValueError(f"unknown update rule kind: {self.kind}")
        if self.decay < 0.0:
            raise ValueError("decay must be >= 0")
        if self.kind in ("U0", "U1") and self.neg_extra not in (None, 0.0):
            raise ValueError("neg_extra is only defined for U2/U3")


@dataclass(frozen=True)
class Event:
    """One observed interaction. `exposed` flags a real impression; unexposed events
    (e.g. items the policy never showed) must not update the state."""

    t: int
    item: int
    y: int  # 1 positive response, 0 observed no-response; ignored if not exposed
    exposed: bool = True


def _weights(events: list[Event], decay: float, t: int) -> np.ndarray:
    return np.exp(-decay * np.array([t - e.t for e in events], dtype=float))


def channel_state(
    A_base: np.ndarray,
    events: list[Event],
    V: np.ndarray,
    ials: IALSConfig,
    decay: float,
    t: int,
    b_positive: bool,
    weight: float | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Exact (A, b) of one event stream under recency weights.

    Args:
        A_base: lam*I + V'V (time-invariant catalog prior).
        events: stream of EXPOSED events for this channel.
        b_positive: True -> b gains (1+alpha)*w*v (positive channel); False -> b stays 0
            (U2's negative stream adds precision only).
        weight: per-event precision-extra coefficient; None -> ials.alpha.
    """
    d = V.shape[1]
    A = A_base.copy()
    b = np.zeros(d)
    if not events:
        return A, b
    w = _weights(events, decay, t)
    coeff = ials.alpha if weight is None else weight
    Ve = V[np.array([e.item for e in events])]
    A = A + coeff * (Ve * w[:, None]).T @ Ve
    if b_positive:
        b = (1.0 + ials.alpha) * (Ve * w[:, None]).sum(axis=0)
    return A, b


@dataclass
class _Channel:
    """Online sufficient statistics for one event stream: B = A - A_base, b, last time."""

    d: int
    B: np.ndarray = field(init=False)
    b: np.ndarray = field(init=False)
    t_last: int | None = None

    def __post_init__(self) -> None:
        self.B = np.zeros((self.d, self.d))
        self.b = np.zeros(self.d)


class DynamicUserTracker:
    """Per-user online state under one H6 update rule (online + batch consistent)."""

    def __init__(self, V: np.ndarray, ials: IALSConfig, cfg: DynamicFoldInConfig):
        self.V = np.asarray(V, dtype=float)
        self.ials = ials
        self.cfg = cfg
        d = self.V.shape[1]
        self.A_base = ials.lam * np.eye(d) + self.V.T @ self.V
        self.events: list[Event] = []
        self._online: dict[str, _Channel] = {}
        if cfg.kind in ("U0", "U1", "U2"):
            self._online = {"main": _Channel(d)}
        else:  # U3 dual channel
            self._online = {"+": _Channel(d), "-": _Channel(d)}

    # ------------------------------------------------------------------ online
    def _route(self, e: Event) -> list[tuple[str, float, bool]]:
        """(channel, precision-extra, b-contributes) slots for one event."""
        c = self.cfg
        if not e.exposed:
            return []
        if c.kind in ("U0", "U1"):
            return [("main", self.ials.alpha, e.y == 1)] if e.y == 1 else []
        if c.kind == "U2":
            neg_extra = self.ials.alpha if c.neg_extra is None else c.neg_extra
            return [("main", self.ials.alpha, True)] if e.y == 1 else [("main", neg_extra, False)]
        return [("+", self.ials.alpha, True)] if e.y == 1 else [("-", self.ials.alpha, True)]

    def observe(self, e: Event) -> None:
        """Ingest one event: exact online update (decay-rescale + rank-one adds)."""
        if self.events and e.t < self.events[-1].t:
            raise ValueError("events must arrive in non-decreasing time order")
        self.events.append(e)
        rho = np.exp(-self.cfg.decay)
        for ch in self._online.values():
            if ch.t_last is not None and e.t > ch.t_last:
                scale = rho ** (e.t - ch.t_last)
                ch.B *= scale
                ch.b *= scale
            ch.t_last = e.t if ch.t_last is None else max(ch.t_last, e.t)
        v = self.V[e.item]
        for name, coeff, adds_b in self._route(e):
            ch = self._online[name]
            ch.B += coeff * np.outer(v, v)
            if adds_b:
                ch.b += (1.0 + self.ials.alpha) * v

    # ------------------------------------------------------------------- state
    def state(self, t: int | None = None) -> MFState:
        """Batch-exact MFState at time t (default: latest observed event time).

        This never includes events with timestamp > t — evaluation responses do not
        enter the state before they are actually observed (test-locked invariant).
        """
        if t is None:
            t = self.events[-1].t if self.events else 0
        return self._compose(self._batch_channels(t), t)

    def online_state(self, t: int | None = None) -> MFState:
        """State from the online accumulators (consistency-test path)."""
        if t is None:
            t = self.events[-1].t if self.events else 0
        return self._compose(self._online_channels(t), t)

    def _batch_channels(self, t: int) -> dict[str, tuple[np.ndarray, np.ndarray]]:
        c, ials = self.cfg, self.ials
        ev_t = [e for e in self.events if e.t <= t]
        if c.kind in ("U0", "U1"):
            pos = [e for e in ev_t if e.exposed and e.y == 1]
            return {"main": channel_state(self.A_base, pos, self.V, ials, c.decay, t, True)}
        if c.kind == "U2":
            pos = [e for e in ev_t if e.exposed and e.y == 1]
            neg = [e for e in ev_t if e.exposed and e.y == 0]
            neg_extra = ials.alpha if c.neg_extra is None else c.neg_extra
            A = channel_state(self.A_base, pos, self.V, ials, c.decay, t, True)[0]
            A_neg, _ = channel_state(A, neg, self.V, ials, c.decay, t, False, weight=neg_extra)
            b = channel_state(self.A_base, pos, self.V, ials, c.decay, t, True)[1]
            return {"main": (A_neg, b)}
        pos = [e for e in ev_t if e.exposed and e.y == 1]
        neg = [e for e in ev_t if e.exposed and e.y == 0]
        return {
            "+": channel_state(self.A_base, pos, self.V, ials, c.decay, t, True),
            "-": channel_state(self.A_base, neg, self.V, ials, c.decay, t, True),
        }

    def _online_channels(self, t: int) -> dict[str, tuple[np.ndarray, np.ndarray]]:
        c = self.cfg
        out = {}
        rho = np.exp(-c.decay)
        for name, ch in self._online.items():
            scale = 1.0 if ch.t_last is None else rho ** max(0, t - ch.t_last)
            out[name] = (self.A_base + scale * ch.B, scale * ch.b)
        return out

    def _compose(self, channels: dict[str, tuple[np.ndarray, np.ndarray]], t: int) -> MFState:
        c = self.cfg
        consumed = tuple(sorted({e.item for e in self.events if e.exposed and e.t <= t}))
        if c.kind in ("U0", "U1", "U2"):
            A, b = channels["main"]
            return MFState(P=np.linalg.inv(A), u=np.linalg.solve(A, b), consumed=consumed)
        A_p, b_p = channels["+"]
        A_m, b_m = channels["-"]
        u_p = np.linalg.solve(A_p, b_p)
        u_m = np.linalg.solve(A_m, b_m)
        u_eff = c.alpha_plus * u_p - c.alpha_minus * u_m
        nrm = np.linalg.norm(u_eff)
        u_eff = u_eff / nrm if nrm > 0 else u_eff
        return MFState(P=np.linalg.inv(A_p), u=u_eff, consumed=consumed)
