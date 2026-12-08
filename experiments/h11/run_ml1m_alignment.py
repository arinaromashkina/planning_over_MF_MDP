"""H11 E11-B — value alignment on MovieLens-1M (LLN, ranking level).

Design: docs/H11_VALUE_ALIGNMENT_DESIGN.md sec. 4 (E11-B). ML-1M is NOT fully
observed, so no decision replay is possible; the measurement is ranking-level:
the internal value's scores over the catalog vs the held-out last-n positives —
the regime where H3 found the planner's internal J anticorrelated with real R@10
and where the reproduction found Plan-1 adds nothing over static cosine.

Protocol = the reproduction exactly (configs/base.yaml): iALS dim=64, alpha=40,
lam=1.0, n_iter=20 on train-prefix positives (rating >= 4); LLN n_test=1, n_valid=1;
user state = U0 fold-in of the prefix (positive-only, the paper's rule). Scores:
cos, dot, tau, delta_s, eta_term, log_pop, plan1 (eta=1) and plan1_eta5 (eta=5
ablation — does a stronger alignment term help or hurt?). Labels: the held-out
test positive (n_test=1 per user => per-user AUC = P(test item outranks a random
candidate)); R@10 of each score reproduces the ranking metric (cos R@10 must match
the reproduction's static_cos ~= 0.070 — sanity gate).

Run: MFMDP_DATA_ROOT=<main repo>/data .venv/bin/python experiments/h11/run_ml1m_alignment.py
Output: outputs/h11/ml1m_alignment.json
"""

from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "h6"))

import run_kuairec_foldin as e5  # ArmState (test-locked == DynamicUserTracker)
from common import paired_bootstrap_ci
from mf_mdp.alignment import auc
from mf_mdp.data.movielens import build_lln
from mf_mdp.mf import IALSConfig, train_ials

IALS_ML1M = IALSConfig(dim=64, alpha=40.0, lam=1.0, n_iter=20)  # configs/base.yaml
ETA = 1.0
SCORE_NAMES = ("plan1", "plan1_eta5", "cos", "dot", "tau", "delta_s", "eta_term",
               "log_pop")


def main():
    t0 = time.time()
    ds = build_lln(min_rating=4, n_test=1, n_valid=1)
    print(f"ML-1M LLN: {len(ds.splits)} test users, {ds.n_items} items "
          f"({time.time()-t0:.0f}s)", flush=True)
    _, V = train_ials(ds.positives_train, ds.n_users, ds.n_items, IALS_ML1M, seed=0)
    vnorm = np.linalg.norm(V, axis=1)
    vnorm = np.where(vnorm == 0, 1.0, vnorm)
    A_base = IALS_ML1M.lam * np.eye(IALS_ML1M.dim) + V.T @ V
    log_pop = np.log1p(np.bincount(ds.positives_train[:, 1],
                                   minlength=ds.n_items).astype(float))

    per_user_auc = {k: [] for k in SCORE_NAMES}
    per_user_r10 = {k: [] for k in SCORE_NAMES}
    for sp in ds.splits:
        st = e5.ArmState(V, IALS_ML1M, A_base, "U0", 0.0)
        st.init_batch(0.0, sp.prefix, np.ones(len(sp.prefix), dtype=int),
                      np.zeros(len(sp.prefix)))
        consumed = np.zeros(ds.n_items, dtype=bool)
        consumed[sp.prefix] = True
        live = np.flatnonzero(~consumed)
        _, _, P = st.matrices()
        u = st.u()
        Vc = V[live]
        uTv = Vc @ u
        un = np.linalg.norm(u)
        cos = uTv / (vnorm[live] * max(un, 1e-300)) if un > 0 else np.zeros(len(live))
        dot = uTv
        Z = (P @ Vc.T).T
        tau = np.einsum("ij,ij->i", Vc, Z)
        ds_ = tau / (1.0 + tau) * (1.0 - uTv)
        eta_term = 1.0 / (1.0 + np.abs(ds_))
        scores = {"plan1": cos + ETA * eta_term, "plan1_eta5": cos + 5.0 * eta_term,
                  "cos": cos, "dot": dot, "tau": tau, "delta_s": ds_,
                  "eta_term": eta_term, "log_pop": log_pop[live]}
        y = np.zeros(len(live))
        test_set = set(int(i) for i in sp.test)
        pos_mask = np.array([i in test_set for i in live])
        y[pos_mask] = 1.0
        for k, s in scores.items():
            per_user_auc[k].append(auc(y, s))
            top10 = set(live[np.argsort(-s, kind="stable")[:10]].tolist())
            per_user_r10[k].append(float(len(top10 & test_set) > 0))
        if len(per_user_auc["cos"]) % 1000 == 0:
            print(f"  {len(per_user_auc['cos'])}/{len(ds.splits)} users "
                  f"({time.time()-t0:.0f}s)", flush=True)

    out = {"config": {"ials": vars(IALS_ML1M), "n_test": 1, "n_valid": 1, "eta": ETA},
           "n_users": len(ds.splits), "scores": {}}
    for k in SCORE_NAMES:
        a = np.array(per_user_auc[k], dtype=float)
        r = np.array(per_user_r10[k], dtype=float)
        out["scores"][k] = {"auc_mean": float(np.nanmean(a)),
                            "auc_ci95": paired_bootstrap_ci(a[~np.isnan(a)]),
                            "recall_at_10": float(r.mean()),
                            "r10_ci95": paired_bootstrap_ci(r)}
    # paired AUC contrasts (the eta-term alignment claim)
    out["paired_auc_deltas"] = {}
    for a, b in (("plan1", "cos"), ("plan1_eta5", "cos"), ("plan1_eta5", "plan1"),
                 ("dot", "cos"), ("log_pop", "cos")):
        d = np.array(per_user_auc[a], dtype=float) - np.array(per_user_auc[b],
                                                              dtype=float)
        d = d[~np.isnan(d)]
        out["paired_auc_deltas"][f"{a}_minus_{b}"] = {
            "mean": float(d.mean()), "ci95": paired_bootstrap_ci(d)}
    out_dir = Path(os.environ.get("MFMDP_OUTPUT_ROOT", "./outputs")) / "h11"
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / "ml1m_alignment.json"
    path.write_text(json.dumps(out, indent=2))
    print(f"-> {path} ({time.time()-t0:.0f}s)")
    for k in SCORE_NAMES:
        s = out["scores"][k]
        print(f"  {k:12s} AUC={s['auc_mean']:.4f}  R@10={s['recall_at_10']:.4f}")


if __name__ == "__main__":
    main()
