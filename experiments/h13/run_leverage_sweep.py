"""H13 E13-1 — the leverage scaling law: planning gain DeltaJ vs d/n_items.

Design: docs/H13_LEVERAGE_RESTORATION_DESIGN.md sec. 3 (E13-1). Env-C generator
(d=16) swept over catalog size n_items in {30, 100, 300, 1000, 3000} — effective
leverage d/n from ~0.5 down to ~0.005 (the real-catalog regime, H11/H12). Same
policies/protocol as E12-C (greedy / Plan-K nsim 25/100, optimistic fold-in, U0
belief, common random numbers, paired deltas). Also records the MEASURED mean
leverage tau = v'Pv at the root state per cell (the x-axis of the law).

Run (server): python experiments/h13/run_leverage_sweep.py
Output: outputs/h13/leverage_sweep.json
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
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "h12"))

import run_kuairec_foldin as e5
from common import paired_bootstrap_ci
from mf_mdp.envs.continuous_env import EnvC, EnvCConfig, gen_theta0s
from run_envc_search_budget import belief_state, choose

IALS_ENV = e5.IALS_CFG
H = 12
N_USERS = 100
SEEDS = tuple(range(6))
GAMMA = 0.9
N_ITEMS_GRID = (30, 100, 300, 1000, 3000)
REGIMES = {"stationary": dict(alpha_pos=0.0, alpha_neg=0.0),
           "drift_strong": dict(alpha_pos=0.6, alpha_neg=-0.2)}
POLICIES = ("greedy", "plank25", "plank100")


def run_cell(n_items, regime, seed):
    env = EnvC(EnvCConfig(seed=seed, H=H, n_items=n_items, **REGIMES[regime]))
    thetas = gen_theta0s(N_USERS, env, seed)
    A_base = IALS_ENV.lam * np.eye(IALS_ENV.dim) + env.V.T @ env.V
    J = {p: [] for p in POLICIES}
    tau_root = []
    for ui, theta0 in enumerate(thetas):
        for p in POLICIES:
            rng = np.random.default_rng((seed * 100003 + ui * 131 + 7) % (2**32))
            st = e5.ArmState(env.V, IALS_ENV, A_base, "U0", 0.0)
            st.init_batch(0.0, np.array([], dtype=int), np.array([], dtype=int),
                          np.array([], dtype=float))
            if p == "greedy":
                P = st.matrices()[2]
                tau_root.append(float(np.mean(np.einsum("ij,jk,ik->i", env.V, P,
                                                         env.V))))
            theta, f, consumed = theta0.copy(), 0, set()
            total = 0.0
            for t in range(H):
                a = choose(p, env.V, belief_state(st, consumed), rng)
                r, term, theta, nf, engaged = env.step(theta, f, a, rng)
                total += (GAMMA ** t) * r
                consumed.add(a)
                st.observe(float(t), a, int(engaged))
                if term:
                    break
                f = nf
            J[p].append(total)
    out = {"n_items": n_items, "regime": regime, "seed": seed,
           "d_over_n": IALS_ENV.dim / n_items,
           "tau_root_mean": float(np.mean(tau_root)),
           "J": {p: float(np.mean(v)) for p, v in J.items()}}
    for p in POLICIES[1:]:
        d = np.array(J[p]) - np.array(J["greedy"])
        out[f"delta_{p}_vs_greedy"] = float(d.mean())
        out[f"delta_{p}_vs_greedy_ci95"] = paired_bootstrap_ci(d)
    return out


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-items", type=int, default=0, help="0 = whole grid")
    ap.add_argument("--regime", default="", choices=["", *REGIMES.keys()])
    ap.add_argument("--seeds", type=int, default=len(SEEDS))
    ap.add_argument("--tag", default="")
    args = ap.parse_args()
    t0 = time.time()
    grid = [args.n_items] if args.n_items else list(N_ITEMS_GRID)
    regimes = [args.regime] if args.regime else list(REGIMES.keys())
    seeds = SEEDS[:args.seeds]
    cells = [run_cell(n, reg, s) for n in grid for reg in regimes for s in seeds]
    by = {}
    for n in grid:
        for reg in regimes:
            cs = [c for c in cells if c["n_items"] == n and c["regime"] == reg]
            key = f"{reg}|n{n}"
            by[key] = {"d_over_n": cs[0]["d_over_n"],
                       "tau_root_mean": float(np.mean([c["tau_root_mean"] for c in cs])),
                       "J": {p: float(np.mean([c["J"][p] for c in cs]))
                             for p in POLICIES}}
            for p in POLICIES[1:]:
                d = np.array([c[f"delta_{p}_vs_greedy"] for c in cs])
                by[key][f"delta_{p}_vs_greedy"] = float(d.mean())
                by[key][f"delta_{p}_vs_greedy_ci95"] = paired_bootstrap_ci(d)
    out = {"config": {"H": H, "n_users": N_USERS, "seeds": list(seeds),
                      "n_items_grid": grid, "regimes": regimes,
                      "policies": POLICIES, "d": IALS_ENV.dim},
           "cells": cells, "by_cell": by}
    out_dir = Path(os.environ.get("MFMDP_OUTPUT_ROOT", "./outputs")) / "h13"
    out_dir.mkdir(parents=True, exist_ok=True)
    tag = f"_{args.tag}" if args.tag else ""
    path = out_dir / f"leverage_sweep{tag}.json"
    path.write_text(json.dumps(out, indent=2))
    print(f"-> {path} ({time.time()-t0:.0f}s)")
    for n in grid:
        for reg in regimes:
            b = by[f"{reg}|n{n}"]
            ci = b["delta_plank100_vs_greedy_ci95"]
            print(f"  {reg:13s} n={n:5d} d/n={b['d_over_n']:.3f} "
                  f"tau={b['tau_root_mean']:.4f} "
                  f"plank100-greedy={b['delta_plank100_vs_greedy']:+.4f} "
                  f"[{ci[0]:+.4f},{ci[1]:+.4f}]")


if __name__ == "__main__":
    main()
