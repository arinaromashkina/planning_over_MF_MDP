"""H11 E11-C — exact value alignment in Env-C (controlled simulator).

Design: docs/H11_VALUE_ALIGNMENT_DESIGN.md sec. 4 (E11-C). The simulator exposes the
TRUE expected immediate reward per candidate, so alignment here is exact (no sampling
error in the target): E[r | theta, f, i] = q_i cos(theta, v_i)(1 - kappa f) *
E_eps[sigmoid(a cos + b q_i + eps)] with the eps-expectation by 48-node Gauss-Hermite
quadrature (same technique as the H7 oracle).

States are visited by the deployed policy: Plan-1-greedy readout on the U0 belief
state (positive-only fold-in of observed engagements, consumed excluded — the H6
closed-loop protocol). Regimes: stationary (no theta drift), drift_medium
(alpha_pos=0.35), drift_strong (alpha_pos=0.6); alpha_neg=-0.2 in drift cells.
Per state: Spearman of each internal score vs true E[r] and the top-1 decision
regret E[r](internal argmax) - max E[r] in true reward units. 8 seeds x 3 regimes x
500 states (subsampled from 100 users x H=12). log_pop is set to 0 (Env-C has no
logging-policy popularity; the pop control is undefined here).

Output: outputs/h11/envc_alignment.json
"""

from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

import numpy as np
from numpy.polynomial.hermite_e import hermegauss

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "h6"))

import run_kuairec_foldin as e5
from common import paired_bootstrap_ci
from mf_mdp.alignment import internal_features, spearman
from mf_mdp.envs.continuous_env import EnvC, EnvCConfig, gen_theta0s
from mf_mdp.mf import IALSConfig

IALS_ENV = IALSConfig(dim=16, alpha=10.0, lam=0.1, n_iter=15)  # H6 Env-C config
ETA = 1.0
H = 12
N_USERS = 100
N_STATES = 500
SEEDS = tuple(range(8))
REGIMES = {"stationary": dict(alpha_pos=0.0, alpha_neg=0.0),
           "drift_medium": dict(alpha_pos=0.35, alpha_neg=-0.2),
           "drift_strong": dict(alpha_pos=0.6, alpha_neg=-0.2)}
GH_X, GH_W = hermegauss(48)
SCORE_NAMES = ("plan1", "cos", "tau", "delta_s", "eta_term")


def true_expected_reward(env: EnvC, theta: np.ndarray, f: int) -> np.ndarray:
    """Exact E[r | theta, f, i] for all items (Gauss-Hermite over latent eps)."""
    c = env.cfg
    cos = env.V @ theta
    z = c.a * cos[None, :] + c.b * env.q[None, :] + c.sigma_obs * GH_X[:, None]
    p = 1.0 / (1.0 + np.exp(-np.clip(z, -30, 30)))
    p_eng = (GH_W[:, None] * p).sum(axis=0) / np.sqrt(2.0 * np.pi)
    return env.q * cos * (1.0 - c.kappa_sat * f) * p_eng


def run_cell(regime: str, seed: int):
    env = EnvC(EnvCConfig(seed=seed, H=H, **REGIMES[regime]))
    rng = np.random.default_rng(100 + seed)
    thetas = gen_theta0s(N_USERS, env, seed)
    vnorm = np.linalg.norm(env.V, axis=1)
    vnorm = np.where(vnorm == 0, 1.0, vnorm)
    A_base = IALS_ENV.lam * np.eye(IALS_ENV.dim) + env.V.T @ env.V
    log_pop = np.zeros(env.n_items)
    rows = []
    for theta0 in thetas:
        st = e5.ArmState(env.V, IALS_ENV, A_base, "U0", 0.0)
        st.init_batch(0.0, np.array([], dtype=int), np.array([], dtype=int),
                      np.array([], dtype=float))
        theta, f = theta0.copy(), 0
        consumed = np.zeros(env.n_items, dtype=bool)
        for _ in range(H):
            live = np.flatnonzero(~consumed)
            if len(live) == 0:
                break
            F = internal_features(st, env.V, vnorm, log_pop, live, ETA)
            er = true_expected_reward(env, theta, f)[live]
            scores = {"plan1": F[:, 0] + ETA * F[:, 3], "cos": F[:, 0], "tau": F[:, 1],
                      "delta_s": F[:, 2], "eta_term": F[:, 3]}
            spe = {k: spearman(s, er) for k, s in scores.items()}
            a_plan1 = int(np.argmax(scores["plan1"]))
            regret = float(er.max() - er[a_plan1])
            rows.append({"spearman": spe, "regret": regret})
            item = int(live[a_plan1])
            r, term, theta, nf, engaged = env.step(theta, f, item, rng)
            consumed[item] = True
            st.observe(float(_), item, int(engaged))
            if term:
                break
            f = nf
    idx = rng.choice(len(rows), min(N_STATES, len(rows)), replace=False)
    rows = [rows[i] for i in idx]
    out = {"regime": regime, "seed": seed, "n_states": len(rows), "scores": {}}
    for k in SCORE_NAMES:
        v = np.array([r["spearman"][k] for r in rows], dtype=float)
        out["scores"][k] = {"spearman_mean": float(np.nanmean(v)),
                            "spearman_ci95": paired_bootstrap_ci(v[~np.isnan(v)])}
    reg = np.array([r["regret"] for r in rows])
    out["top1_regret"] = {"mean": float(reg.mean()),
                          "ci95": paired_bootstrap_ci(reg),
                          "frac_positive": float((reg > 1e-12).mean())}
    return out


def main():
    t0 = time.time()
    cells = [run_cell(regime, seed) for regime in REGIMES for seed in SEEDS]
    by_regime = {}
    for regime in REGIMES:
        cs = [c for c in cells if c["regime"] == regime]
        by_regime[regime] = {"scores": {}, "top1_regret": {}}
        for k in SCORE_NAMES:
            v = np.array([c["scores"][k]["spearman_mean"] for c in cs])
            by_regime[regime]["scores"][k] = {"mean_over_seeds": float(v.mean()),
                                              "per_seed": v.tolist()}
        r = np.array([c["top1_regret"]["mean"] for c in cs])
        fp = np.array([c["top1_regret"]["frac_positive"] for c in cs])
        by_regime[regime]["top1_regret"] = {"mean_over_seeds": float(r.mean()),
                                            "per_seed": r.tolist(),
                                            "frac_positive": float(fp.mean())}
    out = {"config": {"H": H, "n_users": N_USERS, "n_states": N_STATES,
                      "seeds": list(SEEDS), "regimes": REGIMES, "gh_nodes": 48,
                      "ials": vars(IALS_ENV)},
           "cells": cells, "by_regime": by_regime}
    out_dir = Path(os.environ.get("MFMDP_OUTPUT_ROOT", "./outputs")) / "h11"
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / "envc_alignment.json"
    path.write_text(json.dumps(out, indent=2))
    print(f"-> {path} ({time.time()-t0:.0f}s)")
    for regime in REGIMES:
        b = by_regime[regime]
        print(f"  {regime:14s} plan1 spearman={b['scores']['plan1']['mean_over_seeds']:+.4f} "
              f" top1_regret={b['top1_regret']['mean_over_seeds']:.4f} "
              f"(frac>0: {b['top1_regret']['frac_positive']:.3f})")


if __name__ == "__main__":
    main()
