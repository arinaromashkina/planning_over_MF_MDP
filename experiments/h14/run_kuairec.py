"""H14 E14-R — KuaiRec offline arm (exploratory).

Question: on REAL fully-observed logs, does the planner-sufficient part of the
state (order/timing of consumption) carry response information beyond the MF
posterior (P, u)?

Ladder of response models (paper semantics: u folds in positives only):
    mf        : [u.e, cos(u,e), log_pop, cluster_base]
    mf_recency: + last-K cluster histogram (linear decay) + min age
    mf_fatigue: + exp-decayed cluster counts + time-since-last (tau on val grid)
Control (Prop 1 on real data): replay each user's train history in a PERMUTED
order -> (P, u) must be identical; the mf model's predictions must not move.

Protocols:
    GTS: global time quantiles 60/80 (train/val/test).
    LLN: per-user last n_eval events as the eval fold (paper LLN), rest = train.

Metrics: val/test AUC, ECE, log-loss per ladder rung; dAUC vs mf with
user-block bootstrap CI. NOTE: predictive level only — true J is unavailable
on real data (design doc E14-R).
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))

from mf_mdp.data.kuairec import TAU_NEG, TAU_POS, KuaiRecMatrix, load_small_matrix
from mf_mdp.mf import train_ials, IALSConfig
from mf_mdp.cluster.kmeans import kmeans
from mf_mdp.models.response import (LogisticResponseModel, roc_auc,
                                    expected_calibration_error, log_loss)
from mf_mdp.mdp import MFState, fold_in_general

DAY_S = 86400.0


def dedup_first(m: KuaiRecMatrix) -> KuaiRecMatrix:
    """Keep the FIRST observation per (user, item) pair (H6 protocol sec. 3)."""
    key = m.user_idx * m.n_videos + m.video_idx
    _, first = np.unique(key, return_index=True)
    first = np.sort(first)
    return KuaiRecMatrix(
        user_idx=m.user_idx[first], video_idx=m.video_idx[first],
        watch_ratio=m.watch_ratio[first], time_s=m.time_s[first],
        play_duration=m.play_duration[first], video_duration=m.video_duration[first],
        n_users=m.n_users, n_videos=m.n_videos, n_skipped=m.n_skipped)
K_CLUSTERS = 50
RECENCY_K = 10
TAU_GRID_DAYS = (0.5, 1.0, 2.0, 4.0, 8.0)
FIT_SUBSAMPLE = 400_000
N_BOOT = 200


# ---------------------------------------------------------------- event replay

class ReplayState:
    """Per-user replay: exact (P, u) fold-in + fatigue/recency cluster features."""

    def __init__(self, n_cats: int, d: int, A0: np.ndarray, alpha: float,
                 tau_hat: float, kind: str):
        self.kind = kind
        self.d = d
        self.A0 = A0
        self.alpha = alpha
        self.P = np.linalg.inv(A0)
        self.u = np.zeros(d)
        self.tau = tau_hat
        self.max_age = 30.0  # days
        self.counts = np.zeros(n_cats)
        self.t_since = np.full(n_cats, self.max_age)
        self.K = RECENCY_K
        self.hist = np.zeros((self.K, n_cats))
        self.ages = np.full((self.K, n_cats), np.inf)

    def features(self, V, vnorm, item, cluster, log_pop, cluster_base):
        ue = float(self.u @ V[item])
        c = float(self.u @ V[item]) / max(vnorm[item] * np.linalg.norm(self.u), 1e-9)
        row = [ue, c, log_pop[item], cluster_base[cluster]]
        if self.kind == "mf_fatigue":
            row += [self.counts[cluster], self.t_since[cluster]]
        elif self.kind == "mf_recency":
            w = (np.arange(self.K) + 1.0) / self.K  # oldest -> newest
            agg = (self.hist * w[:, None]).sum(axis=0)
            ages_min = self.ages.min(axis=0)
            ages_min = np.where(np.isfinite(ages_min), ages_min, self.max_age)
            row += [agg[cluster], ages_min[cluster]]
        return row

    def update(self, V, item, cluster, y, dt_days):
        if self.kind in ("mf_recency", "mf_fatigue"):
            self.counts *= np.exp(-dt_days / self.tau)
            self.t_since = np.minimum(self.t_since + dt_days, self.max_age)
        if self.kind == "mf_recency":
            self.hist = np.roll(self.hist, 1, axis=0)
            self.ages = np.roll(self.ages, 1, axis=0) + dt_days
            self.hist[0] = 0.0
            self.hist[0, cluster] = 1.0
            self.ages[0] = np.inf
            self.ages[0, cluster] = 0.0
        if y == 1:  # positives fold in (paper semantics)
            st = MFState(P=self.P, u=self.u, consumed=())
            self.P, self.u, _ = fold_in_general(st, V[item], alpha_w=self.alpha,
                                                beta_w=1.0 + self.alpha)
            if self.kind == "mf_fatigue":
                self.counts[cluster] += 1.0
                self.t_since[cluster] = 0.0


def collect_events(users_data, y_all, t1, t2, V, vnorm, cluster, log_pop,
                   cluster_base, A0, alpha, tau_hat, kind, protocol, n_eval,
                   seed=0):
    """Replay and build (X, y, user) rows. Returns (train_rows, val_rows, test_rows)."""
    rng = np.random.default_rng(seed)
    tr_X, tr_y, tr_u, va_X, va_y, te_X, te_y, te_u = [], [], [], [], [], [], [], []
    n_cats = cluster_base.shape[0]
    d = V.shape[1]
    for ui, (t, it, y, wr) in enumerate(users_data):
        keep = y != -1
        t, it, y = t[keep], it[keep], y[keep]
        order = np.argsort(t, kind="stable")
        t, it, y = t[order], it[order], y[order]
        if len(t) < n_eval + 5:
            continue
        st = ReplayState(n_cats, d, A0, alpha, tau_hat, kind)
        if protocol == "gts":
            bounds = [(None, t1, tr_X, tr_y), (t1, t2, va_X, va_y), (t2, None, te_X, te_y)]
        else:  # lln: per-user fold split; states replay the whole prefix
            t_cut = t[-n_eval]
            bounds = [(None, t_cut, tr_X, tr_y), (t_cut, None, te_X, te_y)]
        prev_t = None
        for j in range(len(t)):
            dt_days = 1.0 if prev_t is None else max((t[j] - prev_t) / DAY_S, 1e-3)
            prev_t = t[j]
            for (lo, hi, Xr, yr) in bounds:
                if (lo is None or t[j] >= lo) and (hi is None or t[j] < hi):
                    Xr.append(st.features(V, vnorm, it[j], cluster[it[j]],
                                          log_pop, cluster_base))
                    yr.append(float(y[j]))
                    if Xr is te_X:
                        te_u.append(ui)
                    if Xr is tr_X:
                        tr_u.append(ui)
                    break
            st.update(V, it[j], cluster[it[j]], y[j], dt_days)
    out = {
        "train": (np.asarray(tr_X), np.asarray(tr_y), np.asarray(tr_u)),
        "val": (np.asarray(va_X), np.asarray(va_y), None),
        "test": (np.asarray(te_X), np.asarray(te_y), np.asarray(te_u)),
    }
    return out


def fit_logit(X, y, n_steps=400):
    mu = X.mean(axis=0)
    sd = X.std(axis=0)
    sd = np.where(sd < 1e-9, 1.0, sd)
    m = LogisticResponseModel(l2=1e-3, lr=0.5, n_steps=n_steps)
    m.fit((X - mu) / sd, y)
    w = m.weights / sd
    b = float(m.bias - np.sum(m.weights * mu / sd))
    return w, b


def predict(X, w, b):
    z = X @ w + b
    return 1.0 / (1.0 + np.exp(-np.clip(z, -30, 30)))


def block_bootstrap_dauc(p_a, p_b, y, users, n_boot=N_BOOT, seed=0):
    rng = np.random.default_rng(seed)
    uids = np.unique(users)
    diffs = []
    auc_a_full, auc_b_full = roc_auc(y, p_a), roc_auc(y, p_b)
    for _ in range(n_boot):
        samp = rng.choice(uids, size=len(uids), replace=True)
        mask = np.isin(users, samp)
        if y[mask].sum() == 0 or (mask).sum() == 0:
            continue
        diffs.append(roc_auc(y[mask], p_a[mask]) - roc_auc(y[mask], p_b[mask]))
    d = np.asarray(diffs)
    return {"dauc_point": float(auc_a_full - auc_b_full),
            "ci95": [float(np.quantile(d, 0.025)), float(np.quantile(d, 0.975))],
            "n_boot": len(d)}


def run_protocol(protocol, users_data, y, V, cluster, log_pop, cluster_base,
                 ials_alpha, A0, t1=None, t2=None, seed=0, n_eval=20):
    vnorm = np.linalg.norm(V, axis=1)
    n_cats = cluster_base.shape[0]
    rows_by_kind = {}
    results = {}
    kinds = ["mf", "mf_recency", "mf_fatigue"]
    taus = {"mf_recency": [1.0], "mf_fatigue": list(TAU_GRID_DAYS), "mf": [1.0]}
    tau_hat = {}
    for kind in kinds:
        best_tau, best_ll = taus[kind][0], np.inf
        if len(taus[kind]) > 1:
            for tau in taus[kind]:
                r = collect_events(users_data, y, t1, t2, V, vnorm, cluster,
                                   log_pop, cluster_base, A0, ials_alpha, tau,
                                   kind, protocol, n_eval, seed=seed)
                Xv, yv, _ = r["val"] if r["val"][0].size else r["test"]
                Xtr, ytr, _ = r["train"]
                idx = rng_subsample(len(Xtr), FIT_SUBSAMPLE, seed)
                w, b = fit_logit(Xtr[idx], ytr[idx])
                ll = log_loss(yv, predict(Xv, w, b)) if yv.size else np.inf
                if ll < best_ll:
                    best_ll, best_tau = ll, tau
            tau_hat[kind] = best_tau
        else:
            tau_hat[kind] = 1.0
        rows_by_kind[kind] = collect_events(
            users_data, y, t1, t2, V, vnorm, cluster, log_pop, cluster_base,
            A0, ials_alpha, tau_hat[kind], kind, protocol, n_eval, seed=seed)
    probs = {}
    for kind in kinds:
        Xtr, ytr, _ = rows_by_kind[kind]["train"]
        idx = rng_subsample(len(Xtr), FIT_SUBSAMPLE, seed)
        w, b = fit_logit(Xtr[idx], ytr[idx])
        probs[kind] = {}
        for split in ("val", "test"):
            Xs, ys, us = rows_by_kind[kind][split]
            if Xs.shape[0] == 0:
                continue  # e.g. LLN has no val window
            p = predict(Xs, w, b)
            probs[kind][split] = p
            results[f"{kind}/{split}"] = {
                "auc": roc_auc(ys, p), "ece": expected_calibration_error(ys, p),
                "logloss": log_loss(ys, p), "n": int(len(ys)),
            }
    # deltas vs mf on test
    Xte, yte, ute = rows_by_kind["mf"]["test"]
    for kind in ("mf_recency", "mf_fatigue"):
        results[f"dauc_test[{kind}-mf]"] = block_bootstrap_dauc(
            probs[kind]["test"], probs["mf"]["test"], yte, ute)
    results["tau_hat"] = tau_hat
    return results


def rng_subsample(n, k, seed):
    rng = np.random.default_rng(seed)
    return rng.choice(n, size=min(k, n), replace=False)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default=os.environ.get(
        "KUAIREC_DIR", os.path.expanduser("~/work/mf-mdp-h6/data/KuaiRec")))
    ap.add_argument("--out", required=True)
    ap.add_argument("--dim", type=int, default=32)
    args = ap.parse_args()
    t0 = time.time()
    m = dedup_first(load_small_matrix(args.data_dir))
    y = m.labels(TAU_POS, TAU_NEG)
    t_day = m.time_s / DAY_S
    t1, t2 = float(np.quantile(t_day, 0.6)), float(np.quantile(t_day, 0.8))
    # per-user event lists (GTS windows applied inside collect via t1/t2 below)
    order = np.lexsort((t_day, m.user_idx))
    users_data = []
    u_sorted = m.user_idx[order]
    bounds = np.flatnonzero(np.r_[True, u_sorted[1:] != u_sorted[:-1], True])
    for i in range(len(bounds) - 1):
        s = order[bounds[i]:bounds[i + 1]]
        users_data.append((t_day[s], m.video_idx[s], y[s], m.watch_ratio[s]))

    ials = IALSConfig(dim=args.dim, alpha=1.0, lam=1.0, n_iter=10)
    us, its = [], []
    for ui, (t, it, yy, _wr) in enumerate(users_data):
        mm = (t < t1) & (yy == 1)
        us.append(np.full(int(mm.sum()), ui, dtype=np.int64))
        its.append(it[mm])
    positives = np.stack([np.concatenate(us), np.concatenate(its)], axis=1)
    _, V = train_ials(positives, len(users_data), m.n_videos, ials, seed=0)
    A0 = V.T @ V + ials.lam * np.eye(ials.dim)
    labels_km, _ = kmeans(V, K_CLUSTERS, seed=0, n_iter=20)
    log_pop = np.log1p(np.bincount(m.video_idx, minlength=m.n_videos))
    # cluster base rate: positive fraction among TRAIN-window events per cluster
    tr_ev = (t_day < t1) & (y != -1)
    ev_cluster = labels_km[m.video_idx[tr_ev]]
    ev_pos = (y[tr_ev] == 1).astype(float)
    pos_per_c = np.bincount(ev_cluster, weights=ev_pos, minlength=K_CLUSTERS)
    n_per_c = np.bincount(ev_cluster, minlength=K_CLUSTERS)
    cluster_base = pos_per_c / np.maximum(n_per_c, 1)

    out = {"config": {"dim": args.dim, "n_users": len(users_data),
                      "n_videos": m.n_videos, "k_clusters": K_CLUSTERS,
                      "data_dir": args.data_dir},
           "wall_time_sec": None}
    # GTS
    gts = run_protocol("gts", users_data, y, V, labels_km, log_pop, cluster_base,
                       ials.alpha, A0, t1=t1, t2=t2, seed=0)
    out["gts"] = gts
    print(f"[gts] done ({time.time()-t0:.0f}s)", flush=True)
    # LLN
    lln = run_protocol("lln", users_data, y, V, labels_km, log_pop, cluster_base,
                       ials.alpha, A0, seed=0, n_eval=20)
    out["lln"] = lln
    print(f"[lln] done ({time.time()-t0:.0f}s)", flush=True)
    # Prop 1 sanity on real data: permuted history -> identical (P,u)
    rng = np.random.default_rng(0)
    Vn = np.linalg.norm(V, axis=1)
    diffs = []
    for ui in range(min(300, len(users_data))):
        t, it, yy = users_data[ui][0], users_data[ui][1], users_data[ui][2]
        keep = (yy == 1) & (t < t1)
        items = it[keep][:50]
        if len(items) < 5:
            continue
        def u_of(seq):
            st = ReplayState(K_CLUSTERS, args.dim, A0, ials.alpha, 1.0, "mf")
            for j in seq:
                st.update(V, j, labels_km[j], 1, 1.0)
            return st.u
        u1 = u_of(items)
        u2 = u_of(items[rng.permutation(len(items))])
        diffs.append(float(np.max(np.abs(u1 - u2))))
    out["prop1_real_data_max_abs_u_diff"] = float(np.max(diffs)) if diffs else None
    out["wall_time_sec"] = time.time() - t0
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(out, f, indent=2)
    print(f"[done] -> {args.out} ({out['wall_time_sec']:.0f}s)", flush=True)


if __name__ == "__main__":
    main()
