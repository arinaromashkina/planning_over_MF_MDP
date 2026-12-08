"""H12 E12-C — Env-C positive control: does search budget buy true J in a
high-leverage simulator?

Design: docs/H12_POOL_VS_SEARCH_BUDGET_DESIGN.md sec. 3 (E12-C). Env-C has 30 items
at d=16 (leverage ~0.53 — the high-leverage regime real catalogs lack). The paper
planner (optimistic fold-in transitions, frozen eq. (8) reward, U0 belief over
observed engagements) is run at search budgets greedy / Plan-1 / Plan-K
nsim in {25, 100} in the TRUE environment. If Plan-K does not beat greedy even
here, "search does not pay" extends to the high-leverage boundary (a stronger
negative); if it does, the frontier measurement is validated and the crossover is
characterized.

Pairing: per (cell, seed, user) every policy faces the same theta0 and the same
env rng seed (common random numbers); paired per-user deltas, bootstrap CI95.

Output: outputs/h12/envc_search_budget.json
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

import run_kuairec_foldin as e5
from common import paired_bootstrap_ci
from mf_mdp.envs.continuous_env import EnvC, EnvCConfig, gen_theta0s
from mf_mdp.mdp import MFState
from mf_mdp.planning.planners import PlannerConfig, plan, static_topk

IALS_ENV = e5.IALS_CFG  # dim=16, alpha=10, lam=0.1 — H6 Env-C config
H = 12
N_USERS = 200
SEEDS = tuple(range(8))
GAMMA = 0.9
CELLS = {"stationary": dict(alpha_pos=0.0, alpha_neg=0.0),
         "drift_strong": dict(alpha_pos=0.6, alpha_neg=-0.2)}
POLICIES = ("greedy", "plan1", "plank25", "plank100")


def belief_state(st, consumed):
    return MFState(P=st.matrices()[2], u=st.u(),
                   consumed=tuple(sorted(consumed)))


def choose(policy, V, state, rng):
    if policy == "greedy":
        return static_topk(V, state, 1, "cos")[0]
    if policy == "plan1":
        cfg = PlannerConfig(method="plan1", eta=1.0, gamma=GAMMA, c_uct=1.0,
                            expansion_width=20, plan1_variant="paper")
        return plan(V, state, 1, cfg)[0]
    ns = int(policy[5:])
    cfg = PlannerConfig(method="plank", eta=1.0, gamma=GAMMA, c_uct=1.0,
                        expansion_width=20, n_simulations=ns, horizon=10,
                        plan1_variant="paper")
    return plan(V, state, 1, cfg, rng)[0]


def run_cell(cell, seed):
    env = EnvC(EnvCConfig(seed=seed, H=H, **CELLS[cell]))
    thetas = gen_theta0s(N_USERS, env, seed)
    vnorm = np.linalg.norm(env.V, axis=1)
    vnorm = np.where(vnorm == 0, 1.0, vnorm)
    A_base = IALS_ENV.lam * np.eye(IALS_ENV.dim) + env.V.T @ env.V
    J = {p: [] for p in POLICIES}
    for ui, theta0 in enumerate(thetas):
        for p in POLICIES:
            rng = np.random.default_rng((seed * 100003 + ui * 131 + 7) % (2**32))
            st = e5.ArmState(env.V, IALS_ENV, A_base, "U0", 0.0)
            st.init_batch(0.0, np.array([], dtype=int), np.array([], dtype=int),
                          np.array([], dtype=float))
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
    out = {"cell": cell, "seed": seed, "J": {p: float(np.mean(v))
                                             for p, v in J.items()}}
    for p in POLICIES[1:]:
        d = np.array(J[p]) - np.array(J["greedy"])
        out[f"delta_{p}_vs_greedy"] = float(d.mean())
        out[f"delta_{p}_vs_greedy_ci95"] = paired_bootstrap_ci(d)
    return out


def main():
    import argparse
    global N_USERS
    ap = argparse.ArgumentParser()
    ap.add_argument("--cells", default=",".join(CELLS.keys()))
    ap.add_argument("--seeds", type=int, default=len(SEEDS))
    ap.add_argument("--users", type=int, default=N_USERS)
    ap.add_argument("--tag", default="")
    args = ap.parse_args()
    cells_run = [c for c in args.cells.split(",") if c in CELLS]
    seeds_run = SEEDS[:args.seeds]
    N_USERS = args.users
    t0 = time.time()
    cells = [run_cell(cell, seed) for cell in cells_run for seed in seeds_run]
    by_cell = {}
    for cell in cells_run:
        cs = [c for c in cells if c["cell"] == cell]
        by_cell[cell] = {"J": {p: float(np.mean([c["J"][p] for c in cs]))
                               for p in POLICIES}}
        for p in POLICIES[1:]:
            d = np.array([c[f"delta_{p}_vs_greedy"] for c in cs])
            by_cell[cell][f"delta_{p}_vs_greedy"] = float(d.mean())
            by_cell[cell][f"delta_{p}_vs_greedy_ci95"] = paired_bootstrap_ci(d)
    out = {"config": {"H": H, "n_users": N_USERS, "seeds": list(seeds_run),
                      "gamma": GAMMA, "cells": {k: CELLS[k] for k in cells_run},
                      "policies": POLICIES},
           "cells": cells, "by_cell": by_cell}
    out_dir = Path(os.environ.get("MFMDP_OUTPUT_ROOT", "./outputs")) / "h12"
    out_dir.mkdir(parents=True, exist_ok=True)
    tag = f"_{args.tag}" if args.tag else ""
    path = out_dir / f"envc_search_budget{tag}.json"
    path.write_text(json.dumps(out, indent=2))
    print(f"-> {path} ({time.time()-t0:.0f}s)")
    for cell in cells_run:
        b = by_cell[cell]
        line = f"  {cell:14s} " + "  ".join(f"{p}={b['J'][p]:.3f}" for p in POLICIES)
        print(line)
        for p in POLICIES[1:]:
            ci = b[f"delta_{p}_vs_greedy_ci95"]
            print(f"      {p}-greedy: {b[f'delta_{p}_vs_greedy']:+.4f} "
                  f"[{ci[0]:+.4f}, {ci[1]:+.4f}]")


if __name__ == "__main__":
    main()
