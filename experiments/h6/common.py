"""Shared builders for the H6 experiments (Env-C protocol, mirroring H5 conventions).

The trajectory logging / behavior policy pieces follow experiments/h5/common.py (same
Env-C protocol) so the H6 arms differ from each other ONLY in the user-state update
rule (design doc sec. 5): item factors, reward, horizon, planner and budget are fixed
across arms. U5 (oracle) is not an update rule — it is the true-theta greedy reference
for regret, as in Phase 5 / H5.

Closed-loop contract (locked by tests): at step t the planner sees the state built
from events with timestamp < t only; the env response at step t enters the tracker
AFTER the decision (eval responses never precede observation).
"""

from __future__ import annotations

import time

import numpy as np

from mf_mdp.dynamic import DynamicFoldInConfig, DynamicUserTracker, Event
from mf_mdp.mf import IALSConfig
from mf_mdp.planning.planners import PlannerConfig, plan1_topk


def behavior_policy(env, theta, f, consumed, rng):
    avail = [i for i in range(env.n_items) if i not in consumed] or list(range(env.n_items))
    if rng.random() < 0.3:
        return int(rng.choice(avail))
    return max(avail, key=lambda i: env.q[i] * float(theta @ env.V[i]))


def log_trajectories(env, thetas, rng, max_steps=None):
    trajs = []
    H = max_steps or env.cfg.H
    for theta in thetas:
        th, f, consumed = theta.copy(), 0, set()
        traj = []
        for _ in range(H):
            i = behavior_policy(env, th, f, consumed, rng)
            r, term, th, nf, engaged = env.step(th, f, i, rng)
            traj.append((int(i), int(engaged), int(term)))
            consumed.add(i)
            if term:
                break
            f = nf
        trajs.append(traj)
    return trajs


def positives_from_trajs(trajs, n_users):
    return np.array([(u, t[0]) for u, tr in enumerate(trajs) for t in tr], dtype=np.int64)


def tracker_factory(V, ials_cfg: IALSConfig, kind: str, **kw):
    """Returns f() -> fresh DynamicUserTracker (one per episode)."""
    cfg = DynamicFoldInConfig(kind=kind, **kw)

    def make():
        return DynamicUserTracker(V, ials_cfg, cfg)

    return make


def evaluate_closed_loop(make_tracker, V, env, eval_thetas, planner_cfg: PlannerConfig,
                         per_user_seeds, true_rank_k: int = 10,
                         after_observe=None):
    """Closed-loop true J of Plan-1 driven by an H6 update rule.

    Per user: fresh episode in the TRUE env (cold start, empty history); at step t the
    tracker state holds events < t; Plan-1 recommends one item; the env responds; the
    response is observed as (t, item, y=engaged, exposed=True). Returns per-user
    returns plus diagnostic trajectories (state error vs true theta, Rec/ nDCG vs the
    true-theta top-k ranking, per-step state-build+plan latency).

    after_observe: optional callable (t, tracker, shown_item, rng) invoked right after
    the real observation — used by the ablation to inject corrupted/fake events
    (e.g. treating unexposed items as negatives; the H6 critical-rule violation arm).
    """

    def _noop(*a):
        return None

    after_observe = after_observe or _noop
    rets, diag = [], []
    for theta, seed in zip(eval_thetas, per_user_seeds):
        rng = np.random.default_rng(seed)
        tr = make_tracker()
        th, f, total = theta.copy(), 0, 0.0
        cos_errs, rec_hits, ndcgs, lat = [], [], [], []
        for t in range(env.cfg.H):
            t0 = time.perf_counter()
            st = tr.state(t)
            rec = plan1_topk(V, st, 1, planner_cfg)
            lat.append(time.perf_counter() - t0)
            if not rec:  # catalog exhausted (e.g. corrupted arms over-mark consumed)
                break
            i = rec[0]
            # true-theta ranking quality of the recommendation (unconsumed catalog)
            mask = np.ones(env.n_items, bool)
            for c in st.consumed:
                mask[c] = False
            true_score = env.q * (env.V @ th)
            true_score[~mask] = -np.inf
            order = np.argsort(-true_score)
            rank = int(np.flatnonzero(order == i)[0])
            rec_hits.append(float(rank < true_rank_k))
            ndcgs.append(float(1.0 / np.log2(rank + 2.0)) if rank < true_rank_k else 0.0)
            un = np.linalg.norm(st.u)
            cos_errs.append(1.0 - float(st.u @ th) / (un * np.linalg.norm(th)) if un > 0 else 1.0)
            r, term, th, nf, engaged = env.step(th, f, i, rng)
            total += (env.cfg.gamma ** t) * r
            tr.observe(Event(t=t, item=i, y=int(engaged), exposed=True))
            after_observe(t, tr, i, rng)
            if term:
                break
            f = nf
        rets.append(total)
        diag.append({"cos_err": cos_errs, "rec_hit": rec_hits, "ndcg": ndcgs,
                     "latency_s": lat, "steps": len(cos_errs)})
    return rets, diag


def evaluate_oracle_greedy(env, eval_thetas, per_user_seeds):
    """True-theta greedy reference (U5): q*cos(theta, v) over unconsumed items."""
    rets = []
    for theta, seed in zip(eval_thetas, per_user_seeds):
        rng = np.random.default_rng(seed)
        th, f, consumed, total = theta.copy(), 0, set(), 0.0
        for t in range(env.cfg.H):
            avail = [i for i in range(env.n_items) if i not in consumed] or list(range(env.n_items))
            i = max(avail, key=lambda j: env.q[j] * float(th @ env.V[j]))
            r, term, th, nf, engaged = env.step(th, f, i, rng)
            total += (env.cfg.gamma ** t) * r
            consumed.add(i)
            if term:
                break
            f = nf
        rets.append(total)
    return rets


def paired_bootstrap_ci(diff: np.ndarray, n_boot: int = 2000, seed: int = 0) -> list[float]:
    """Percentile CI95 of the mean of paired differences."""
    rng = np.random.default_rng(seed)
    boots = np.empty(n_boot)
    for b in range(n_boot):
        idx = rng.integers(0, len(diff), len(diff))
        boots[b] = np.mean(diff[idx])
    return [float(np.quantile(boots, 0.025)), float(np.quantile(boots, 0.975))]
