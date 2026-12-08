"""H6 E5 — decision-level validation of dynamic fold-in rules on KuaiRec (fully observed).

Pre-registered protocol: docs/H6_KUAIREC_PROTOCOL.md (2026-12-05). Summary:

- KuaiRec small_matrix is ~fully observed (4.49M valid rows over 1,411 users x 3,327
  items, one row per pair; the release's big_matrix is the SPARSE log and is not used):
  every kept pair is a confirmed exposure with a real watch_ratio => valid observed
  negatives AND decision-level replay with real outcomes (the two things KuaiRand-1K
  could not provide in E4). Rows with missing response fields (3.9%) are dropped.
- Labels (a priori): y=1 iff watch_ratio >= 1.0; y=0 iff watch_ratio < 0.5; the middle
  band [0.5, 1.0) is exposed-but-ambiguous -> enters NO channel (ambiguity != negative),
  but the item is still consumed. Sensitivity variant: tau_pos = 2.0.
- GTS split: train 60% / val 20% / test 20% of the global time range. iALS (dim=16,
  alpha=10, lam=0.1, n_iter=15) trained once per seed on train positives, FROZEN, shared
  by all arms. Arms differ ONLY in the user-state update rule.
- PRIMARY: decision replay on the test window. Per user: state from the full pre-test
  history (train+val); H=20 steps; the frozen readout (greedy cosine; Plan-1 value as
  secondary) picks from items with an observed test outcome not consumed pre-test; the
  REAL observed outcome is revealed (r = y; secondary r = watch_ratio clipped at 2.0);
  the tracker ingests the event (ambiguous band: consumed but no channel update).
  J(u) = mean_k r_k. Episode clock: decay ages the state to the earliest still-pending
  candidate timestamp before each pick (monotone; real pair timestamps, protocol sec. 4).
- U4 tuning: (decay, alpha_minus) selected on the VALIDATION window decision replay only
  (grid decay {0,.05,.1,.2,.4}/day x alpha_minus {0,.25,.5,1,2,4} — alpha_minus=0 lets
  validation DISABLE the negative channel, Amendment 2), per seed. Test data is never
  touched by selection.
- SECONDARY: next-positive ranking replay over the test window (Recall@10, MRR@10,
  median rank; 1-based ranks, optimistic ties); predictive logistic diagnostic on MF
  features (subsampled users, diagnostic only).
- Statistics: paired per-user deltas vs U0, bootstrap CI95, per seed and pooled
  (per-user mean delta across seeds). Verdict rules in the protocol sec. 2.

Fast path: ArmState keeps per-channel (B, b) sufficient statistics exactly like
DynamicUserTracker (same channel_state init, same decay-rescale + rank-one adds, same
composition); tests/test_h6_kuairec.py locks ArmState == DynamicUserTracker.

Output: outputs/h6/kuairec_foldin.json
"""

from __future__ import annotations

import argparse
import copy
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from common import paired_bootstrap_ci
from mf_mdp.data.kuairec import TAU_NEG, TAU_POS, KuaiRecMatrix, load_small_matrix
from mf_mdp.dynamic import Event
from mf_mdp.dynamic.foldin import channel_state
from mf_mdp.mf import IALSConfig, train_ials
from mf_mdp.mdp import MFState, fold_in, reward
from mf_mdp.models.features import FeatureEncoder, features_for
from mf_mdp.models.response import (LogisticResponseModel, expected_calibration_error,
                                    log_loss, roc_auc)

IALS_CFG = IALSConfig(dim=16, alpha=10.0, lam=0.1, n_iter=15)
H_EPISODE = 20
WR_CLIP = 2.0
TRAIN_FRAC, VAL_FRAC = 0.6, 0.8  # global time quantiles (train end, val end)
DECAY_FIXED = 0.2  # per day; U1/U2/U3 fixed value (a priori, protocol sec. 4)
U4_GRID = [(dec, am) for dec in (0.0, 0.05, 0.1, 0.2, 0.4)
           for am in (0.0, 0.25, 0.5, 1.0, 2.0, 4.0)]  # am=0: validation may disable the
# negative channel entirely (Amendment 2, 2026-12-05 — before the confirmatory run)
SEEDS = (0, 1, 2, 3, 4)
DIAG_USERS = 300  # predictive diagnostic subsample
DAY_S = 86400.0

ARMS_FIXED = {  # kind, decay, alpha_minus (alpha_plus = 1 everywhere)
    "U0": dict(kind="U0", decay=0.0),
    "U1": dict(kind="U1", decay=DECAY_FIXED),
    "U2": dict(kind="U2", decay=DECAY_FIXED),
    "U3": dict(kind="U3", decay=DECAY_FIXED, alpha_minus=1.0),
}


# --------------------------------------------------------------------------- fast state
class ArmState:
    """Per-user channel sufficient statistics for one arm (fast replay path).

    Mirrors DynamicUserTracker exactly: channels hold (B, b) with A = A_base + B;
    decay rescales ALL channels to the global last-event time; rank-one adds use the
    paper confidence convention; U3/U4 compose u_eff = normalize(a+ u+ - a- u-).
    Equivalence is test-locked in tests/test_h6_kuairec.py.
    """

    def __init__(self, V, ials: IALSConfig, A_base, kind, decay, alpha_plus=1.0, alpha_minus=1.0):
        self.V, self.ials, self.A_base = V, ials, A_base
        self.kind, self.decay = kind, decay
        self.alpha_plus, self.alpha_minus = alpha_plus, alpha_minus
        d = V.shape[1]
        names = ("main",) if kind in ("U0", "U1", "U2") else ("+", "-")
        self.ch = {n: [np.zeros((d, d)), np.zeros(d)] for n in names}  # B, b
        self.t_last: float | None = None

    def init_batch(self, t, items, ys, ev_t):
        """Exact batch init from a history of LABELED events (y in {0,1}), vectorized."""
        ev = [Event(t=float(tt), item=int(i), y=int(y)) for tt, i, y in zip(ev_t, items, ys)]
        pos = [e for e in ev if e.y == 1]
        neg = [e for e in ev if e.y == 0]
        if self.kind in ("U0", "U1"):
            A, b = channel_state(self.A_base, pos, self.V, self.ials, self.decay, t, True)
            self.ch["main"] = [A - self.A_base, b]
        elif self.kind == "U2":
            A, b = channel_state(self.A_base, pos, self.V, self.ials, self.decay, t, True)
            A2, _ = channel_state(A, neg, self.V, self.ials, self.decay, t, False)
            self.ch["main"] = [A2 - self.A_base, b]
        else:
            A_p, b_p = channel_state(self.A_base, pos, self.V, self.ials, self.decay, t, True)
            A_m, b_m = channel_state(self.A_base, neg, self.V, self.ials, self.decay, t, True)
            self.ch["+"] = [A_p - self.A_base, b_p]
            self.ch["-"] = [A_m - self.A_base, b_m]
        self.t_last = float(t) if ev else None

    def age_to(self, t):
        """Decay-rescale all channels to time t (monotone; no channel add)."""
        t = float(t)
        if self.t_last is not None and t > self.t_last and self.decay > 0.0:
            s = np.exp(-self.decay * (t - self.t_last))
            for B, b in self.ch.values():
                B *= s
                b *= s
        self.t_last = t if self.t_last is None else max(self.t_last, t)

    def observe(self, t, item, y):
        """Rank-one online update for one LABELED event (ambiguous events never arrive)."""
        self.age_to(t)
        v = self.V[item]
        vv = np.outer(v, v)
        a = self.ials.alpha
        if self.kind in ("U0", "U1"):
            if y == 1:
                self.ch["main"][0] += a * vv
                self.ch["main"][1] += (1.0 + a) * v
        elif self.kind == "U2":
            self.ch["main"][0] += a * vv
            if y == 1:
                self.ch["main"][1] += (1.0 + a) * v
        else:
            name = "+" if y == 1 else "-"
            self.ch[name][0] += a * vv
            self.ch[name][1] += (1.0 + a) * v

    def matrices(self):
        """(A_planner, b_planner, P) of the planner-facing channel(s), as the tracker."""
        if self.kind in ("U0", "U1", "U2"):
            B, b = self.ch["main"]
            A = self.A_base + B
            return A, b, np.linalg.inv(A)
        B_p, _ = self.ch["+"]
        A_p = self.A_base + B_p
        return A_p, self.ch["+"][1], np.linalg.inv(A_p)

    def u(self):
        if self.kind in ("U0", "U1", "U2"):
            A, b, _ = self.matrices()
            return np.linalg.solve(A, b)
        B_p, b_p = self.ch["+"]
        B_m, b_m = self.ch["-"]
        u_p = np.linalg.solve(self.A_base + B_p, b_p)
        u_m = np.linalg.solve(self.A_base + B_m, b_m)
        u_eff = self.alpha_plus * u_p - self.alpha_minus * u_m
        nrm = np.linalg.norm(u_eff)
        return u_eff / nrm if nrm > 0 else u_eff


# --------------------------------------------------------------------------- data prep
def dedup_first(m: KuaiRecMatrix):
    """Keep the FIRST observation per (user, item) pair (protocol sec. 3)."""
    key = m.user_idx * m.n_videos + m.video_idx
    _, first = np.unique(key, return_index=True)
    first = np.sort(first)
    return KuaiRecMatrix(
        user_idx=m.user_idx[first], video_idx=m.video_idx[first],
        watch_ratio=m.watch_ratio[first], time_s=m.time_s[first],
        play_duration=m.play_duration[first], video_duration=m.video_duration[first],
        n_users=m.n_users, n_videos=m.n_videos, n_skipped=m.n_skipped)


def build_user_events(m: KuaiRecMatrix, y: np.ndarray):
    """Per-user time-sorted event tuples (t_day, item, y, wr); y=-1 = ambiguous band."""
    t_day = m.time_s / DAY_S
    order = np.lexsort((t_day, m.user_idx))
    u_sorted = m.user_idx[order]
    bounds = np.flatnonzero(np.r_[True, u_sorted[1:] != u_sorted[:-1], True])
    users = []
    for i in range(len(bounds) - 1):
        s = order[bounds[i]:bounds[i + 1]]
        users.append((t_day[s], m.video_idx[s], y[s], m.watch_ratio[s]))
    return users


def split_windows(t_day, frac_train=TRAIN_FRAC, frac_val=VAL_FRAC):
    t1 = float(np.quantile(t_day, frac_train))
    t2 = float(np.quantile(t_day, frac_val))
    return t1, t2


def _train_pairs(users_data, t1):
    us, its = [], []
    for ui, (t, it, y, wr) in enumerate(users_data):
        m = (t < t1) & (y == 1)
        us.append(np.full(int(m.sum()), ui, dtype=np.int64))
        its.append(it[m])
    return np.stack([np.concatenate(us), np.concatenate(its)], axis=1)


# --------------------------------------------------------------------------- replays
def _pick(u, V, vnorm, cand, readout, st, eta=1.0, sim="cos"):
    """Greedy cosine or Plan-1-value argmax over candidate item ids (vectorized)."""
    if len(cand) == 0:
        return -1
    Vc = V[cand]
    if readout == "greedy":
        s = (Vc @ u) / vnorm[cand]
        return int(cand[int(np.argmax(s))])
    # plan1 value: r(s, a) = sim(u, v_a) + eta / (1 + |Delta_s(a)|), paper eq. (8);
    # Delta_s(a) = l/(1+l) * (1 - u'v), l = v'Pv — vectorized over candidates
    _, _, P = st.matrices()
    Z = (P @ Vc.T).T
    lev = np.einsum("ij,ij->i", Vc, Z)
    uTv = Vc @ u
    ds = lev / (1.0 + lev) * (1.0 - uTv)
    un, vn = np.linalg.norm(u), vnorm[cand]
    cos = np.where((un > 0) & (vn > 0), uTv / np.where(vn == 0, 1.0, vn) / max(un, 1e-300), 0.0)
    vals = cos + eta / (1.0 + np.abs(ds))
    return int(cand[int(np.argmax(vals))])


def decision_replay(st: ArmState, V, vnorm, hist_consumed, cand, cand_t, cand_y, cand_wr,
                    H, readout="greedy", static=False, frozen_clock=False):
    """One H-step episode over candidates with REAL observed outcomes.

    Returns (mean binary reward, mean clipped watch_ratio, chosen items). J is NaN when
    the user has no candidates (excluded pairwise in aggregation). `static=True` freezes
    the initial ranking (paper Static reference). Decay ages the state to the earliest
    still-pending candidate timestamp before each pick (monotone episode clock);
    `frozen_clock=True` (Amendment 2 robustness variant) ages once to the test-window
    frontier and disables within-episode aging (controls the time-compression artifact).
    """
    avail = np.zeros(len(V), dtype=bool)
    avail[cand] = True
    avail &= ~hist_consumed
    rewards, wrs, chosen = [], [], []
    u0 = None
    for _ in range(H):
        live = np.flatnonzero(avail)
        if len(live) == 0:
            break
        if not frozen_clock or not rewards:
            clock = float(np.min(cand_t[avail[cand]]))  # earliest still-pending outcome
            st.age_to(clock)
        if static:
            if u0 is None:
                u0 = st.u()
            u = u0
        else:
            u = st.u()
        a = _pick(u, V, vnorm, live, readout, st)
        j = int(np.flatnonzero(cand == a)[0])
        y_obs, wr_obs = int(cand_y[j]), float(cand_wr[j])
        rewards.append(float(y_obs if y_obs >= 0 else 0))  # ambiguous band earns 0
        wrs.append(min(wr_obs, WR_CLIP))
        chosen.append(a)
        avail[a] = False
        if y_obs >= 0:  # ambiguous band: consumed but NO channel update
            obs_t = st.t_last if frozen_clock else cand_t[j]
            st.observe(obs_t, a, y_obs)
    if not rewards:
        return float("nan"), float("nan"), chosen
    return float(np.mean(rewards)), float(np.mean(wrs)), chosen


def ranking_replay(st: ArmState, V, vnorm, consumed_mask, ev_t, ev_item, ev_y):
    """Next-positive ranking over the user's real test event stream.

    At each y=1 event the state is aged to the event time, then the item is ranked among
    unconsumed catalog items by cos(u, .) (1-based rank = 1 + #strictly greater scores;
    optimistic tie handling, documented). The event is then consumed and, if labeled,
    ingested. Returns per-positive-event 1-based ranks.
    """
    ranks = []
    for t, it, y in zip(ev_t, ev_item, ev_y):
        if y == 1:
            st.age_to(t)
            u = st.u()
            nrm = np.linalg.norm(u)
            if nrm > 0:
                s = (V @ u) / (vnorm * nrm)
                s[consumed_mask] = -np.inf
                ranks.append(int(1 + np.count_nonzero(s > s[it])))
            else:
                ranks.append(int(np.count_nonzero(~consumed_mask)))  # worst rank
        consumed_mask[it] = True
        if y >= 0:
            st.observe(t, it, y)
    return ranks


# --------------------------------------------------------------------------- tuning
def tune_u4(V, vnorm, A_base, users, hist_train, val_cands):
    """Select (decay, alpha_minus) by mean validation decision-replay J (per seed).

    Channel sufficient statistics depend on decay only; alpha_minus enters solely at
    composition, so per (user, decay) the channels are built once and each alpha_minus
    runs its own episode from a deep copy.
    """
    table = {}
    decays = sorted({d for d, _ in U4_GRID})
    ams = sorted({a for _, a in U4_GRID})
    for dec in decays:
        per_am = {am: [] for am in ams}
        for ui in users:
            t, it, y, wr = hist_train[ui]
            labeled = y >= 0
            base = ArmState(V, IALS_CFG, A_base, "U3", dec)
            base.init_batch(t[-1] if len(t) else 0.0, it[labeled], y[labeled], t[labeled])
            cand, cand_t, cand_y, cand_wr, hist_consumed = val_cands[ui]
            for am in ams:
                st = copy.deepcopy(base)
                st.alpha_minus = am
                j, _, _ = decision_replay(st, V, vnorm, hist_consumed,
                                          cand, cand_t, cand_y, cand_wr, H_EPISODE)
                per_am[am].append(j)
        for am, js in per_am.items():
            table[(dec, am)] = float(np.nanmean(js))
    best = max(table, key=table.get)
    return {"decay": best[0], "alpha_minus": best[1], "val_J": table[best],
            "grid": {f"{d}|{a}": v for (d, a), v in sorted(table.items())}}


# --------------------------------------------------------------------------- per-seed
def run_seed(seed, users_data, n_users, n_items):
    t0 = time.time()
    t_day_all = np.concatenate([u[0] for u in users_data])
    t1, t2 = split_windows(t_day_all)
    train_pairs = _train_pairs(users_data, t1)
    _, V = train_ials(train_pairs, n_users, n_items, IALS_CFG, seed=seed)
    vnorm = np.linalg.norm(V, axis=1)
    vnorm = np.where(vnorm == 0, 1.0, vnorm)
    A_base = IALS_CFG.lam * np.eye(IALS_CFG.dim) + V.T @ V
    log_pop = np.log1p(np.bincount(train_pairs[:, 1], minlength=n_items).astype(float))

    # per-user windows: train history / val candidates / pre-test history / test
    hist_train, val_cands, hist_pretest, test_cands, test_events = {}, {}, {}, {}, {}
    for ui, (t, it, y, wr) in enumerate(users_data):
        tr = t < t1
        hist_train[ui] = (t[tr], it[tr], y[tr], wr[tr])
        consumed_tr = np.zeros(n_items, dtype=bool)
        consumed_tr[it[tr]] = True
        va = (t >= t1) & (t < t2)
        val_cands[ui] = (it[va], t[va], y[va], wr[va], consumed_tr)
        pre = t < t2
        hist_pretest[ui] = (t[pre], it[pre], y[pre], wr[pre])
        consumed_pre = np.zeros(n_items, dtype=bool)
        consumed_pre[it[pre]] = True
        te = t >= t2
        test_cands[ui] = (it[te], t[te], y[te], wr[te], consumed_pre)
        test_events[ui] = (t[te], it[te], y[te])

    # U4 selection on validation only (never touches test)
    u4 = tune_u4(V, vnorm, A_base, range(n_users), hist_train, val_cands)
    print(f"  seed {seed}: U4 -> decay={u4['decay']} alpha_minus={u4['alpha_minus']} "
          f"val_J={u4['val_J']:.4f} ({time.time()-t0:.0f}s)", flush=True)

    arms = dict(ARMS_FIXED)
    arms["U4"] = dict(kind="U3", decay=u4["decay"], alpha_minus=u4["alpha_minus"])

    def make_st(arm):
        kw = arms[arm]
        return ArmState(V, IALS_CFG, A_base, kw["kind"], kw["decay"],
                        alpha_minus=kw.get("alpha_minus", 1.0))

    def init_from(st, hist, ui):
        t, it, y, wr = hist[ui]
        labeled = y >= 0
        st.init_batch(t[-1] if len(t) else 0.0, it[labeled], y[labeled], t[labeled])

    # ---- primary: decision replay on test (greedy; Plan-1 secondary; Static/Oracle refs)
    decision = {a: {"J": [], "wr": []} for a in list(arms) + ["Static", "Plan1_U0", "Plan1_U4"]}
    decision_fc = {a: {"J": [], "wr": []} for a in list(arms) + ["Static"]}  # Amendment 2
    oracle_J = []
    for ui in range(n_users):
        cand, cand_t, cand_y, cand_wr, consumed_pre = test_cands[ui]
        obs = cand_y[cand_y >= 0]  # hindsight oracle: top-H observed binary outcomes
        oracle_J.append(float(np.mean(np.sort(obs)[-H_EPISODE:])) if len(obs) else float("nan"))
        for arm in arms:
            st = make_st(arm)
            init_from(st, hist_pretest, ui)
            j, w, _ = decision_replay(st, V, vnorm, consumed_pre, cand, cand_t, cand_y,
                                      cand_wr, H_EPISODE)
            decision[arm]["J"].append(j)
            decision[arm]["wr"].append(w)
            st = make_st(arm)
            init_from(st, hist_pretest, ui)
            j, w, _ = decision_replay(st, V, vnorm, consumed_pre, cand, cand_t, cand_y,
                                      cand_wr, H_EPISODE, frozen_clock=True)
            decision_fc[arm]["J"].append(j)
            decision_fc[arm]["wr"].append(w)
        st = make_st("U0")  # Static: frozen root ranking, no updates
        init_from(st, hist_pretest, ui)
        j, w, _ = decision_replay(st, V, vnorm, consumed_pre, cand, cand_t, cand_y,
                                  cand_wr, H_EPISODE, static=True)
        decision["Static"]["J"].append(j)
        decision["Static"]["wr"].append(w)
        st = make_st("U0")
        init_from(st, hist_pretest, ui)
        j, w, _ = decision_replay(st, V, vnorm, consumed_pre, cand, cand_t, cand_y,
                                  cand_wr, H_EPISODE, static=True, frozen_clock=True)
        decision_fc["Static"]["J"].append(j)
        decision_fc["Static"]["wr"].append(w)
        for arm, name in (("U0", "Plan1_U0"), ("U4", "Plan1_U4")):
            st = make_st(arm)
            init_from(st, hist_pretest, ui)
            j, w, _ = decision_replay(st, V, vnorm, consumed_pre, cand, cand_t, cand_y,
                                      cand_wr, H_EPISODE, readout="plan1")
            decision[name]["J"].append(j)
            decision[name]["wr"].append(w)

    # ---- secondary: next-positive ranking replay on test (per-user metrics)
    ranking = {a: {"r10": [], "mrr": [], "ranks": []} for a in arms}
    for ui in range(n_users):
        t, it, y = test_events[ui]
        consumed_init = np.zeros(n_items, dtype=bool)
        consumed_init[hist_pretest[ui][1]] = True
        for arm in arms:
            st = make_st(arm)
            init_from(st, hist_pretest, ui)
            ranks = ranking_replay(st, V, vnorm, consumed_init.copy(), t, it, y)
            r = np.asarray(ranks, dtype=float)
            ranking[arm]["ranks"].extend(ranks)
            ranking[arm]["r10"].append(float(np.mean(r <= 10)) if len(r) else float("nan"))
            ranking[arm]["mrr"].append(float(np.mean(np.where(r <= 10, 1.0 / r, 0.0)))
                                       if len(r) else float("nan"))

    # ---- diagnostic: predictive response model on MF features (subsampled users)
    diag = _predictive_diagnostic(arms, make_st, hist_train, val_cands, test_events,
                                  hist_pretest, V, log_pop, n_users, seed)

    out = {"seed": seed, "t1": t1, "t2": t2, "u4_selection": u4,
           "decision": decision, "decision_frozenclock": decision_fc,
           "oracle_J": oracle_J, "ranking": ranking,
           "diagnostic": diag, "runtime_s": time.time() - t0}
    print(f"  seed {seed} done ({time.time()-t0:.0f}s)", flush=True)
    return out


class _LenOnly:
    """consumed stand-in exposing only __len__ (state_feature_vector uses len())."""

    __slots__ = ("n",)

    def __init__(self, n):
        self.n = n

    def __len__(self):
        return self.n


def _predictive_diagnostic(arms, make_st, hist_train, val_cands, test_events,
                           hist_pretest, V, log_pop, n_users, seed):
    """Logistic response model on MF features: one continuous replay per user over
    train -> val -> test events; features computed BEFORE observing each labeled event;
    fit on train+val, scored on test. Diagnostic only (H6: predictive != decision)."""
    rng = np.random.default_rng(1000 + seed)
    sub = np.sort(rng.choice(n_users, size=min(DIAG_USERS, n_users), replace=False))
    res = {}
    for arm in arms:
        Xtr, ytr, Xte, yte = [], [], [], []
        for ui in sub:
            st = make_st(arm)
            n_seen = 0
            t, it, y, wr = hist_train[ui]
            for tt, ii, yy in zip(t, it, y):
                if yy >= 0:
                    Xtr.append(features_for(_mf_state(st, n_seen), V, int(ii), log_pop))
                    ytr.append(float(yy))
                    st.observe(tt, int(ii), int(yy))
                n_seen += 1
            cand, cand_t, cand_y, _, _ = val_cands[ui]
            for ii, tt, yy in zip(cand, cand_t, cand_y):
                if yy >= 0:
                    Xtr.append(features_for(_mf_state(st, n_seen), V, int(ii), log_pop))
                    ytr.append(float(yy))
                    st.observe(tt, int(ii), int(yy))
                n_seen += 1
            t, it, y = test_events[ui]
            for tt, ii, yy in zip(t, it, y):
                if yy >= 0:
                    Xte.append(features_for(_mf_state(st, n_seen), V, int(ii), log_pop))
                    yte.append(float(yy))
                    st.observe(tt, int(ii), int(yy))
                n_seen += 1
        enc = FeatureEncoder()
        model = LogisticResponseModel(l2=1e-3, lr=0.5, n_steps=500)
        Xtr, ytr = np.asarray(Xtr), np.asarray(ytr)
        Xte, yte = np.asarray(Xte), np.asarray(yte)
        model.fit(enc.fit_transform(Xtr), ytr)
        p = model.predict_proba(enc.transform(Xte))
        res[arm] = {"n_test": int(len(yte)), "base_rate": float(yte.mean()),
                    "log_loss": float(log_loss(yte, p)), "auc": float(roc_auc(yte, p)),
                    "ece": float(expected_calibration_error(yte, p))}
    return res


def _mf_state(st: ArmState, n_consumed: int = 0) -> MFState:
    _, _, P = st.matrices()
    return MFState(P=P, u=st.u(), consumed=_LenOnly(n_consumed))


# --------------------------------------------------------------------------- aggregate
def summarize(per_seed):
    out = {"decision": {}, "decision_frozenclock": {}, "ranking": {}, "diagnostic": {}}
    for key, dst in (("decision", "decision"), ("decision_frozenclock", "decision_frozenclock")):
        for a in per_seed[0][key]:
            J = np.array([ps[key][a]["J"] for ps in per_seed], dtype=float)
            wr = np.array([ps[key][a]["wr"] for ps in per_seed], dtype=float)
            out[dst][a] = {"J_mean": float(np.nanmean(J)), "wr_mean": float(np.nanmean(wr)),
                           "_J": J}
    rank_arms = list(per_seed[0]["ranking"].keys())
    for a in rank_arms:
        r10 = np.array([ps["ranking"][a]["r10"] for ps in per_seed], dtype=float)
        mrr = np.array([ps["ranking"][a]["mrr"] for ps in per_seed], dtype=float)
        all_ranks = np.concatenate([np.asarray(ps["ranking"][a]["ranks"], dtype=float)
                                    for ps in per_seed])
        out["ranking"][a] = {"recall_at_10": float(np.nanmean(r10)),
                             "mrr_at_10": float(np.nanmean(mrr)),
                             "median_rank": float(np.median(all_ranks)),
                             "_r10": r10}

    # paired deltas vs U0: per-user mean across seeds (complete pairs), bootstrap CI95
    for key in ("decision", "decision_frozenclock"):
        base = out[key]["U0"]["_J"]
        for a in out[key]:
            D = out[key][a]["_J"] - base
            diff = np.nanmean(D, axis=0)
            diff = diff[~np.isnan(diff)]
            out[key][a]["delta_vs_U0"] = float(diff.mean())
            out[key][a]["delta_ci95"] = paired_bootstrap_ci(diff)
            out[key][a]["n_paired_users"] = int(len(diff))
            out[key][a]["per_seed"] = [
                {"seed": ps["seed"],
                 "delta": float(np.nanmean(np.asarray(ps[key][a]["J"], dtype=float)
                                           - np.asarray(ps[key]["U0"]["J"], dtype=float)))}
                for ps in per_seed]
    base_r = out["ranking"]["U0"]["_r10"]
    for a in rank_arms:
        D = out["ranking"][a]["_r10"] - base_r
        diff = np.nanmean(D, axis=0)
        diff = diff[~np.isnan(diff)]
        out["ranking"][a]["delta_r10_vs_U0"] = float(diff.mean())
        out["ranking"][a]["delta_r10_ci95"] = paired_bootstrap_ci(diff)
    for key in ("decision", "decision_frozenclock"):
        for a in out[key]:
            out[key][a].pop("_J", None)
    for a in rank_arms:
        out["ranking"][a].pop("_r10", None)
    out["oracle_J_mean"] = float(np.nanmean([np.nanmean(ps["oracle_J"]) for ps in per_seed]))
    out["u4_selections"] = [{"seed": ps["seed"], **{k: v for k, v in ps["u4_selection"].items()
                                                    if k != "grid"}} for ps in per_seed]
    for a in per_seed[0]["diagnostic"]:
        out["diagnostic"][a] = {k: float(np.mean([ps["diagnostic"][a][k] for ps in per_seed]))
                                for k in per_seed[0]["diagnostic"][a]}
    return out


def verdict(summary):
    """Pre-registered verdict rules (protocol sec. 2)."""
    u4 = summary["decision"]["U4"]
    dec_pos = u4["delta_vs_U0"] > 0 and u4["delta_ci95"][0] > 0
    r = summary["ranking"]["U4"]
    rank_noninferior = r["delta_r10_ci95"][0] >= -0.005
    rank_pos = r["delta_r10_ci95"][0] > 0
    if dec_pos and rank_noninferior:
        return "SUPPORTED"
    if u4["delta_ci95"][1] <= 0 and not rank_pos:
        return "REJECTED"
    if dec_pos != rank_pos and (u4["delta_ci95"][0] > 0 or r["delta_r10_ci95"][1] < 0):
        return "SPLIT"
    return "INCONCLUSIVE"


# --------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=len(SEEDS))
    ap.add_argument("--users", type=int, default=0, help="0 = all users (smoke: subsample)")
    ap.add_argument("--tau-pos", type=float, default=TAU_POS)
    ap.add_argument("--tau-neg", type=float, default=TAU_NEG)
    ap.add_argument("--tag", default="")
    args = ap.parse_args()
    t0 = time.time()

    m = dedup_first(load_small_matrix())
    y = m.labels(args.tau_pos, args.tau_neg)
    print(f"KuaiRec small_matrix: {m.n_users} users x {m.n_videos} items, {len(y)} events "
          f"({m.n_skipped} rows skipped: missing response) ({time.time()-t0:.0f}s)",
          flush=True)
    users_data = build_user_events(m, y)
    if args.users:
        rng = np.random.default_rng(0)
        keep = np.sort(rng.choice(len(users_data), args.users, replace=False))
        users_data = [users_data[i] for i in keep]
        print(f"subsample: {len(users_data)} users", flush=True)

    per_seed = [run_seed(s, users_data, len(users_data), m.n_videos) for s in range(args.seeds)]
    summary = summarize(per_seed)
    summary["verdict"] = verdict(summary)

    payload = {
        "config": {"seeds": list(range(args.seeds)), "H": H_EPISODE, "ials": vars(IALS_CFG),
                   "tau_pos": args.tau_pos, "tau_neg": args.tau_neg,
                   "train_frac": TRAIN_FRAC, "val_frac": VAL_FRAC,
                   "decay_fixed": DECAY_FIXED, "u4_grid": U4_GRID, "wr_clip": WR_CLIP,
                   "arms_fixed": ARMS_FIXED, "diag_users": DIAG_USERS,
                   "users_subsample": args.users},
        "data": {"n_users": m.n_users, "n_items": m.n_videos, "n_events": int(len(y)),
                 "n_skipped_missing_response": int(m.n_skipped),
                 "positive_rate": float((y == 1).mean()),
                 "negative_rate": float((y == 0).mean()),
                 "ambiguous_rate": float((y == -1).mean()),
                 "time_range_days": [float(m.time_s.min() / DAY_S),
                                     float(m.time_s.max() / DAY_S)]},
        "per_seed": per_seed, "summary": summary,
    }
    try:
        root = Path(__file__).resolve().parent.parent.parent
        payload["git"] = {
            "commit": subprocess.check_output(["git", "rev-parse", "--short", "HEAD"],
                                              cwd=root).decode().strip(),
            "branch": subprocess.check_output(["git", "rev-parse", "--abbrev-ref", "HEAD"],
                                              cwd=root).decode().strip()}
    except Exception:
        payload["git"] = None
    out_dir = Path(os.environ.get("MFMDP_OUTPUT_ROOT", "./outputs")) / "h6"
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"kuairec_foldin{('_' + args.tag) if args.tag else ''}.json"
    path.write_text(json.dumps(payload))
    print(f"-> {path} ({time.time()-t0:.0f}s total); verdict: {summary['verdict']}")


if __name__ == "__main__":
    main()
