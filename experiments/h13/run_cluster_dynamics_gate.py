"""H13 E13-0 — GATE: does state-dependent CLUSTER-level preference dynamics exist
in KuaiRec? (Design: docs/H13_LEVERAGE_RESTORATION_DESIGN.md sec. 3.)

Before any cluster-MDP investment: measure whether a user's RECENT consumption of
a taste cluster shifts the realized outcome of the next item from that cluster,
controlling for cluster base rate, item popularity and user base rate. Sign of the
own-cluster recent-count coefficient: > 0 assimilation, < 0 satiation, ~ 0 — no
cluster dynamics (the H13b hypothesis then has no soil; the line pivots to the
Direction-3 freshness decomposition without E13-2/E13-3 costs).

Measurement (both protocols):
- clusters: k-means (K=50, seed) over frozen iALS V trained on train-window
  positives; cluster/item/user base rates from the train window only;
- eval-window events in time order; own_recent = #events of the event's cluster in
  the previous W=20 events (spanning the window boundary);
- logistic y ~ own_recent + cluster_base + log_pop + user_base (pooled, primary)
  and a within-user demeaned variant (robustness); CI by user-bootstrap;
- cluster base-rate heterogeneity vs label-permutation null;
- Env-C control (drift_strong must give +, stationary ~ 0): validates that the
  measurement detects planted dynamics.

Output: outputs/h13/cluster_dynamics_gate.json with the gate verdict.
"""

from __future__ import annotations

import json
import os
import sys
import time
from collections import deque
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "h6"))

import run_kuairec_foldin as e5
from common import paired_bootstrap_ci
from mf_mdp.cluster import kmeans
from mf_mdp.data.kuairec import TAU_NEG, TAU_POS, load_small_matrix
from mf_mdp.mf import train_ials
from mf_mdp.models.response import LogisticResponseModel

K_CLUSTERS = 50
W_RECENT = 20
SEEDS = (0, 1)
FEATURES = ("own_recent", "cluster_base", "log_pop", "user_base")


def fit_logit(X, y, n_steps=400):
    mu, sd = X.mean(axis=0), np.where(X.std(axis=0) == 0, 1.0, X.std(axis=0))
    m = LogisticResponseModel(l2=1e-3, lr=0.5, n_steps=n_steps)
    m.fit((X - mu) / sd, y)
    return m.weights, (mu, sd)


def measure(users_events, eval_mask_fn, item_cluster, cluster_base, log_pop,
            user_base, n_users):
    """Collect (y, features) over eval events; users_events: per-user (t, it, y, wr)."""
    rows_X, rows_y, rows_u = [], [], []
    for ui, (t, it, y, wr) in enumerate(users_events):
        ev_mask = eval_mask_fn(ui, t)
        if not ev_mask.any():
            continue
        recent = deque(maxlen=W_RECENT)
        for j in range(len(t)):
            c = item_cluster[it[j]]
            if ev_mask[j]:
                own_recent = sum(1 for cc in recent if cc == c)
                rows_X.append((own_recent, cluster_base[c], log_pop[it[j]],
                               user_base[ui]))
                rows_y.append(float(y[j]) if y[j] >= 0 else 0.0)
                rows_u.append(ui)
            recent.append(c)
    X = np.array(rows_X)
    y = np.array(rows_y)
    u = np.array(rows_u)
    w, _ = fit_logit(X, y)
    # within-user demeaned robustness variant
    Xd, yd = X.copy(), y.copy()
    for ui in np.unique(u):
        m = u == ui
        Xd[m] -= Xd[m].mean(axis=0)
        yd[m] -= yd[m].mean()
    wd, _ = fit_logit(Xd, yd)
    # user-bootstrap CI for the pooled own_recent coefficient
    rng = np.random.default_rng(0)
    uniq = np.unique(u)
    boots = []
    for b in range(50):
        take = rng.choice(uniq, len(uniq), replace=True)
        idx = np.concatenate([np.flatnonzero(u == ui) for ui in take])
        wb, _ = fit_logit(X[idx], y[idx], n_steps=300)
        boots.append(wb[0])
    ci = [float(np.quantile(boots, 0.025)), float(np.quantile(boots, 0.975))]
    return {"coef": {name: float(wi) for name, wi in zip(FEATURES, w)},
            "coef_within_user": {name: float(wi) for name, wi in zip(FEATURES, wd)},
            "own_recent_ci95": ci, "n_events": int(len(y)),
            "base_rate": float(y.mean())}


def gate_kuairec(protocol, users_data, n_items, seed):
    t_day_all = np.concatenate([u[0] for u in users_data])
    t1, t2 = e5.split_windows(t_day_all)
    if protocol == "gts":
        train_pairs = e5._train_pairs(users_data, t1)
    else:
        us, its = [], []
        for ui, (t, it, y, wr) in enumerate(users_data):
            if len(t) < 105:
                continue
            m1 = (y == 1)[:-100]
            us.append(np.full(int(m1.sum()), ui))
            its.append(it[:-100][m1])
        train_pairs = np.stack([np.concatenate(us), np.concatenate(its)], axis=1)
    _, V = train_ials(train_pairs, len(users_data), n_items, e5.IALS_CFG, seed=seed)
    item_cluster, centers = kmeans(V, K_CLUSTERS, seed=seed)
    # train-window base rates
    y_all = np.concatenate([u[2] for u in users_data])
    t_all = np.concatenate([u[0] for u in users_data])
    it_all = np.concatenate([u[1] for u in users_data])
    if protocol == "gts":
        tr_mask = t_all < t1

        def eval_mask_fn(ui, t):
            return t >= t2
    else:
        tr_mask = np.zeros(len(t_all), dtype=bool)
        off = 0
        for u in users_data:
            n = len(u[0])
            tr_mask[off: off + max(0, n - 100)] = True
            off += n

        def eval_mask_fn(ui, t):
            n = len(t)
            m = np.zeros(n, dtype=bool)
            if n >= 105:  # match the replay's eligible population
                m[-100:] = True
            return m

    labeled_tr = tr_mask & (y_all >= 0)
    cluster_base = np.zeros(K_CLUSTERS)
    for c in range(K_CLUSTERS):
        m = labeled_tr & (item_cluster[it_all] == c)
        cluster_base[c] = float(y_all[m].mean()) if m.any() else float(y_all[labeled_tr].mean())
    log_pop = np.log1p(np.bincount(it_all[tr_mask & (y_all == 1)],
                                   minlength=n_items).astype(float))
    user_base = np.zeros(len(users_data))
    gmean = float(y_all[labeled_tr].mean())
    off = 0
    for ui, u in enumerate(users_data):
        n = len(u[0])
        m = tr_mask[off:off + n] & (u[2] >= 0)
        user_base[ui] = (u[2][m].sum() + 5 * gmean) / (m.sum() + 5) if m.any() else gmean
        off += n
    res = measure(users_data, eval_mask_fn, item_cluster, cluster_base, log_pop,
                  user_base, len(users_data))
    # cluster base-rate heterogeneity vs item-label permutation null
    rng = np.random.default_rng(seed)
    obs = float(np.var(cluster_base))
    null = []
    for _ in range(200):
        perm = rng.permutation(item_cluster)
        cb = np.zeros(K_CLUSTERS)
        for c in range(K_CLUSTERS):
            m = labeled_tr & (perm[it_all] == c)
            cb[c] = float(y_all[m].mean()) if m.any() else gmean
        null.append(float(np.var(cb)))
    het = {"var_base_rates": obs, "null_mean": float(np.mean(null)),
           "null_q95": float(np.quantile(null, 0.95)),
           "significant": bool(obs > np.quantile(null, 0.95))}
    return {"protocol": protocol, "seed": seed, "K": K_CLUSTERS, **res,
            "heterogeneity": het}


def gate_envc():
    from mf_mdp.envs.continuous_env import EnvC, EnvCConfig, gen_theta0s
    out = {}
    for cell, kw in (("stationary", dict(alpha_pos=0.0, alpha_neg=0.0)),
                     ("drift_strong", dict(alpha_pos=0.6, alpha_neg=-0.2))):
        env = EnvC(EnvCConfig(seed=0, H=50, **kw))
        rng = np.random.default_rng(0)
        thetas = gen_theta0s(300, env, 0)
        K = 10
        item_cluster, _ = kmeans(env.V, K, seed=0)
        users_events = []
        for th in thetas:
            theta, f, consumed = th.copy(), 0, set()
            ev_t, ev_i, ev_y = [], [], []
            for step in range(50):
                avail = [i for i in range(env.n_items) if i not in consumed] \
                    or list(range(env.n_items))
                i = max(avail, key=lambda a: env.q[a] * float(theta @ env.V[a])) \
                    if rng.random() < 0.7 else int(rng.choice(avail))
                r, term, theta, nf, engaged = env.step(theta, f, i, rng)
                ev_t.append(float(step))
                ev_i.append(i)
                ev_y.append(int(engaged))
                consumed.add(i)
                if term:
                    break
                f = nf
            users_events.append((np.array(ev_t), np.array(ev_i), np.array(ev_y),
                                 np.zeros(len(ev_t))))
        cluster_base = np.zeros(K)
        for c in range(K):
            ys = [y for (_, it, y, _) in users_events for i, y in zip(it, y)
                  if item_cluster[i] == c]
            cluster_base[c] = float(np.mean(ys)) if ys else 0.5
        log_pop = np.zeros(env.n_items)
        user_base = np.array([np.mean(u[2]) for u in users_events])
        res = measure(users_events, lambda ui, t: np.ones(len(t), dtype=bool),
                      item_cluster, cluster_base, log_pop, user_base,
                      len(users_events))
        out[cell] = {"own_recent_coef": res["coef"]["own_recent"],
                     "own_recent_ci95": res["own_recent_ci95"],
                     "within_user_coef": res["coef_within_user"]["own_recent"],
                     "n_events": res["n_events"]}
    return out


def main():
    t0 = time.time()
    m = e5.dedup_first(load_small_matrix())
    y = m.labels(TAU_POS, TAU_NEG)
    users_data = e5.build_user_events(m, y)
    print(f"data loaded ({time.time()-t0:.0f}s)", flush=True)

    out = {"config": {"K": K_CLUSTERS, "W": W_RECENT, "seeds": list(SEEDS),
                      "features": FEATURES}, "kuairec": [], "envc": {}}
    for protocol in ("lln", "gts"):
        for seed in SEEDS:
            r = gate_kuairec(protocol, users_data, m.n_videos, seed)
            out["kuairec"].append(r)
            print(f"  {protocol} seed{seed}: own_recent coef "
                  f"{r['coef']['own_recent']:+.4f} CI {r['own_recent_ci95']} "
                  f"({time.time()-t0:.0f}s)", flush=True)
    out["envc"] = gate_envc()
    print(f"  envc: {out['envc']}", flush=True)

    # gate verdict (design sec. 3): significant own_recent coef in >= 3 of 4
    # KuaiRec cells with the same sign + heterogeneity significant + Env-C control
    # recovers the planted sign
    sig_cells = 0
    signs = []
    for r in out["kuairec"]:
        lo, hi = r["own_recent_ci95"]
        if lo > 0 or hi < 0:
            sig_cells += 1
            signs.append(np.sign(r["coef"]["own_recent"]))
    het_ok = all(r["heterogeneity"]["significant"] for r in out["kuairec"])
    envc_ok = (out["envc"]["drift_strong"]["own_recent_coef"] > 0
               and out["envc"]["stationary"]["own_recent_ci95"][0] <= 0
               <= out["envc"]["stationary"]["own_recent_ci95"][1])
    same_sign = len(set(signs)) == 1 and len(signs) > 0
    gate = "PASS" if (sig_cells >= 3 and same_sign and het_ok and envc_ok) else "FAIL"
    out["gate"] = {"verdict": gate, "sig_cells": sig_cells, "same_sign": same_sign,
                   "heterogeneity_ok": het_ok, "envc_control_ok": envc_ok}
    out_dir = Path(os.environ.get("MFMDP_OUTPUT_ROOT", "./outputs")) / "h13"
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / "cluster_dynamics_gate.json"
    path.write_text(json.dumps(out, indent=2))
    print(f"-> {path} ({time.time()-t0:.0f}s); GATE: {gate}")


if __name__ == "__main__":
    main()
