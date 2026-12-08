"""H6 main experiment — closed-loop planning over dynamic user embeddings (Env-C).

Arms (design doc sec. 5; item factors V, reward eq. (8), horizon, Plan-1 planner,
users, seeds and search budget are FROZEN across arms — only the user-state update
rule differs):

  U0  positive-only ALS fold-in (paper baseline, mf.user_state semantics)
  U1  positive-only + fixed recency decay (lambda = 0.15, half-life ~4.6 steps)
  U2  exposure-aware signed fold-in (decay 0.15; observed skips add precision only)
  U3  dual channel u_eff = normalize(u+ - u-) over observed pos/neg (decay 0.15)
  U4  U3 with (decay, alpha_minus) selected on VALIDATION users only (never eval)
  U5  oracle: true-theta greedy (reference for regret, not an update rule)

Regimes (Env-C, H=12 — longer than Phase-5 H=6 so decay/forgetting has room to
matter; logged in docs): stationary control, drift_medium (Env-C defaults),
drift_strong (assimilation 0.6 / reversion 0.2 / satiation 0.4).

Pre-registered (doc sec. 7): seeds = 8, n_eval = 300 cold-start users,
practically significant |dJ| >= 0.005, paired percentile CI95 over per-user
differences (fixed eval users per seed, averaged across seeds).
Primary contrasts: U3-U0 and U2-U0 in drift regimes; a component verdict is
SUPPORTED only if the CI95 excludes 0, the effect reaches 0.005, and the stationary
control is not significantly broken.

Output: outputs/h6/planning_results.json
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from common import (evaluate_closed_loop, evaluate_oracle_greedy, log_trajectories,
                    paired_bootstrap_ci, positives_from_trajs, tracker_factory)
from mf_mdp.envs.continuous_env import EnvC, EnvCConfig, gen_theta0s
from mf_mdp.mf import IALSConfig, train_ials
from mf_mdp.planning.planners import PlannerConfig

IALS_CFG = IALSConfig(dim=16, alpha=10.0, lam=0.1, n_iter=15)
PLANNER_CFG = PlannerConfig(method="plan1", sim="cos", eta=1.0, gamma=0.9,
                            plan1_variant="post", plan1_pool=100)
N_TRAIN = 2500
N_EVAL = 300
N_VAL = 150
DELTA_J_MIN = 0.005
DECAY_FIXED = 0.15
U4_GRID = [(dec, am) for dec in (0.05, 0.1, 0.15, 0.3) for am in (0.25, 0.5, 1.0, 2.0)]

REGIMES = {
    "stationary": dict(alpha_pos=0.0, alpha_neg=0.0, lam=0.0, kappa_sat=0.0),
    "drift_medium": dict(alpha_pos=0.35, alpha_neg=-0.2, lam=0.1, kappa_sat=0.3),
    "drift_medstrong": dict(alpha_pos=0.5, alpha_neg=-0.28, lam=0.15, kappa_sat=0.35),
    "drift_strong": dict(alpha_pos=0.6, alpha_neg=-0.35, lam=0.2, kappa_sat=0.4),
    # dynamics decomposition (which component drives the update-rule gain?).
    # NOTE (found 2026-11-21, server stage): Env-C re-normalizes theta to the unit sphere
    # after every step, so with the default theta0=0 any lam>0 is a NO-OP (scaling cancels).
    # "reversion_only" below is therefore dynamics-equivalent to stationary (documented;
    # its cells serve as a second stationary control). A genuine reversion regime needs a
    # NON-ZERO anchor: "reversion_anchor" sets theta0 to a fixed direction (e1), making
    # normalize((1-lam)theta + lam*theta0) actually move theta toward the anchor.
    "reversion_only": dict(alpha_pos=0.0, alpha_neg=0.0, lam=0.25, kappa_sat=0.0),
    "reversion_anchor": dict(alpha_pos=0.0, alpha_neg=0.0, lam=0.25, kappa_sat=0.0,
                             theta0="e1"),
    "assimilation_only": dict(alpha_pos=0.5, alpha_neg=-0.3, lam=0.0, kappa_sat=0.0),
    "satiation_only": dict(alpha_pos=0.0, alpha_neg=0.0, lam=0.0, kappa_sat=0.5),
}

def apply_regime_overrides(env, cfg_over):
    """Apply regime-level env overrides beyond EnvCConfig (e.g. a non-zero theta0 anchor)."""
    t0 = cfg_over.get("theta0")
    if t0 == "e1":
        v = np.zeros(env.cfg.d)
        v[0] = 1.0
        env.theta0 = v
    elif t0 is not None:
        raise ValueError(f"unknown theta0 preset: {t0}")


def fixed_arms(V):
    return {
        "U0": tracker_factory(V, IALS_CFG, "U0"),
        "U1": tracker_factory(V, IALS_CFG, "U1", decay=DECAY_FIXED),
        "U2": tracker_factory(V, IALS_CFG, "U2", decay=DECAY_FIXED),
        "U3": tracker_factory(V, IALS_CFG, "U3", decay=DECAY_FIXED,
                              alpha_plus=1.0, alpha_minus=1.0),
    }


def select_u4_on_validation(V, env, seed, n_val=N_VAL):
    """U4: pick (decay, alpha_minus) by closed-loop J on VALIDATION users only."""
    val_thetas = gen_theta0s(n_val, env, seed=7000 + seed)
    val_seeds = [seed * 3000011 + k for k in range(n_val)]
    best, best_j = None, -np.inf
    for dec, am in U4_GRID:
        rets, _ = evaluate_closed_loop(tracker_factory(V, IALS_CFG, "U3", decay=dec,
                                                       alpha_plus=1.0, alpha_minus=am),
                                       V, env, val_thetas, PLANNER_CFG, val_seeds)
        j = float(np.mean(rets))
        if j > best_j:
            best_j, best = j, (dec, am)
    return best, best_j


def run_seed(seed, regime, n_train=N_TRAIN, n_eval=N_EVAL, n_val=N_VAL, horizon=12):
    cfg_over = dict(REGIMES[regime])
    env = EnvC(EnvCConfig(seed=seed, H=horizon,
                          **{k: v for k, v in cfg_over.items() if k != "theta0"}))
    apply_regime_overrides(env, cfg_over)
    rng = np.random.default_rng(seed)
    train_thetas = gen_theta0s(n_train, env, seed=1000 + seed)
    trajs = log_trajectories(env, train_thetas, rng)
    positives = positives_from_trajs(trajs, n_train)
    _, V = train_ials(positives, n_train, env.n_items, IALS_CFG, seed=seed)

    eval_thetas = gen_theta0s(n_eval, env, seed=5000 + seed)
    eval_seeds = [seed * 1000003 + k for k in range(n_eval)]

    arms = dict(fixed_arms(V))
    (dec, am), val_j = select_u4_on_validation(V, env, seed, n_val)
    arms["U4"] = tracker_factory(V, IALS_CFG, "U3", decay=dec, alpha_plus=1.0, alpha_minus=am)

    per_user, diag = {}, {}
    for name, mk in arms.items():
        t0 = time.time()
        rets, dg = evaluate_closed_loop(mk, V, env, eval_thetas, PLANNER_CFG, eval_seeds)
        per_user[name] = rets
        diag[name] = {"diag": dg, "eval_s": time.time() - t0}
    t0 = time.time()
    oracle = evaluate_oracle_greedy(env, eval_thetas, eval_seeds)
    per_user["U5_oracle"] = oracle
    diag["U5_oracle"] = {"eval_s": time.time() - t0}
    return {"per_user_rets": per_user, "diag": diag,
            "u4_selection": {"decay": dec, "alpha_minus": am, "val_J": val_j}}


def _mean_by_step(trajs: list[list[float]]) -> list[float]:
    """NaN-padded mean over trajectories of different lengths (early termination)."""
    L = max(len(x) for x in trajs)
    pad = np.full((len(trajs), L), np.nan)
    for i, x in enumerate(trajs):
        pad[i, : len(x)] = x
    return np.nanmean(pad, axis=0).tolist()


def summarize(per_seed):
    names = list(per_seed[0]["per_user_rets"].keys())
    agg, secondary = {}, {}
    for name in names:
        across = np.mean([ps["per_user_rets"][name] for ps in per_seed], axis=0)
        agg[name] = {"J_mean": float(np.mean(across)), "J_std": float(np.std(across))}
        dgs = [ps["diag"][name].get("diag") for ps in per_seed if ps["diag"][name].get("diag")]
        if dgs:
            secondary[name] = {
                "cos_err_by_step": _mean_by_step([d["cos_err"] for g in dgs for d in g]),
                "rec10": float(np.mean([np.mean(d["rec_hit"]) for g in dgs for d in g])),
                "ndcg10": float(np.mean([np.mean(d["ndcg"]) for g in dgs for d in g])),
                "latency_ms_mean": float(np.mean([np.mean(d["latency_s"]) * 1e3 for g in dgs for d in g])),
                "eval_s_mean": float(np.mean([ps["diag"][name]["eval_s"] for ps in per_seed])),
            }
    contrasts = {}
    for name in names:
        if name == "U0":
            continue
        d = np.mean([np.asarray(ps["per_user_rets"][name]) - np.asarray(ps["per_user_rets"]["U0"])
                     for ps in per_seed], axis=0)
        lo, hi = paired_bootstrap_ci(d)
        m = float(np.mean(d))
        contrasts[f"{name}-U0"] = {"dJ_mean": m, "ci95_users": [lo, hi],
                                   "significant_positive": bool(m >= DELTA_J_MIN and lo > 0),
                                   "significant_negative": bool(m <= -DELTA_J_MIN and hi < 0)}
    for name in names:
        if name == "U5_oracle":
            continue
        d_or = np.mean([np.asarray(ps["per_user_rets"]["U5_oracle"]) - np.asarray(ps["per_user_rets"][name])
                        for ps in per_seed], axis=0)
        contrasts[f"oracle_regret-{name}"] = {"mean": float(np.mean(d_or)),
                                              "ci95_users": paired_bootstrap_ci(d_or)}
    return agg, contrasts, secondary


def git_info():
    try:
        root = Path(__file__).resolve().parent.parent.parent
        commit = subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], cwd=root).decode().strip()
        branch = subprocess.check_output(["git", "rev-parse", "--abbrev-ref", "HEAD"], cwd=root).decode().strip()
    except Exception:
        commit, branch = None, None
    return commit, branch


def run_cell(regime, seed, cfg):
    """One (regime, seed) cell -> per-cell JSON (server-farm mode)."""
    out = run_seed(seed, regime, n_train=cfg["n_train"], n_eval=cfg["n_eval"],
                   n_val=cfg["n_val"], horizon=cfg["horizon"])
    commit, branch = git_info()
    payload = {"cell": {"regime": regime, "seed": seed}, "config": cfg,
               "git": {"commit": commit, "branch": branch}, "result": out}
    out_dir = Path(os.environ.get("MFMDP_OUTPUT_ROOT", "./outputs")) / "h6" / "big"
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"cell_{cfg['tag']}_{regime}_{seed:03d}.json"
    path.write_text(json.dumps(payload))
    print(f"-> {path}")


def merge_cells(pattern, out_name="big_summary.json"):
    """Aggregate per-cell JSONs (optionally restricted to a regime subset) into one summary."""
    files = sorted(Path().glob(pattern))
    if not files:
        raise SystemExit(f"no cell files match {pattern}")
    per_regime = {}
    configs = {}
    for fp in files:
        payload = json.loads(fp.read_text())
        cell = payload["cell"]
        per_regime.setdefault(cell["regime"], []).append(payload["result"])
        configs.setdefault(cell["regime"], payload["config"])
    commit, branch = git_info()
    all_out = {}
    for regime, per_seed in sorted(per_regime.items()):
        agg, contrasts, secondary = summarize(per_seed)
        all_out[regime] = {"aggregate": agg, "contrasts": contrasts, "secondary": secondary,
                           "u4_selections": [ps["u4_selection"] for ps in per_seed],
                           "n_seeds": len(per_seed)}
        print(f"=== regime={regime} (seeds={len(per_seed)}) ===")
        for name, a in agg.items():
            print(f"  {name:10s} J={a['J_mean']:.4f} +- {a['J_std']:.4f}")
        for cname, c in contrasts.items():
            print(f"  {cname:22s} dJ={c.get('dJ_mean', c.get('mean')):+.4f} CI95={c['ci95_users']}")
    payload = {"config": {"cells": [str(f) for f in files], "per_regime": configs,
                          "delta_j_min": DELTA_J_MIN},
               "git": {"commit": commit, "branch": branch},
               "results": all_out}
    out_dir = Path(os.environ.get("MFMDP_OUTPUT_ROOT", "./outputs")) / "h6"
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / out_name
    path.write_text(json.dumps(payload, indent=2))
    print(f"-> {path}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=8)
    ap.add_argument("--regimes", nargs="*", default=["stationary", "drift_medium", "drift_strong"],
                    choices=list(REGIMES))
    ap.add_argument("--n-eval", type=int, default=N_EVAL)
    ap.add_argument("--n-val", type=int, default=N_VAL)
    ap.add_argument("--n-train", type=int, default=N_TRAIN)
    ap.add_argument("--horizon", type=int, default=12)
    ap.add_argument("--cell", nargs=2, metavar=("REGIME", "SEED"), default=None)
    ap.add_argument("--merge", metavar="GLOB", default=None)
    ap.add_argument("--merge-out", default="big_summary.json")
    ap.add_argument("--tag", default="big")
    ap.add_argument("--quick", action="store_true")
    args = ap.parse_args()
    if args.quick:
        args.seeds, args.regimes = 2, ["drift_medium"]

    if args.merge:
        merge_cells(args.merge, args.merge_out)
        return
    if args.cell:
        regime, seed = args.cell[0], int(args.cell[1])
        if regime not in REGIMES:
            raise SystemExit(f"unknown regime {regime}")
        cfg = {"seeds": 1, "n_eval": args.n_eval, "n_val": args.n_val,
               "n_train": args.n_train, "horizon": args.horizon,
               "regimes": [regime], "decay_fixed": DECAY_FIXED, "tag": args.tag,
               "ials": vars(IALS_CFG),
               "planner": {k: v for k, v in vars(PLANNER_CFG).items() if not callable(v)}}
        run_cell(regime, seed, cfg)
        return

    all_out = {}
    for regime in args.regimes:
        t0 = time.time()
        per_seed = [run_seed(s, regime, n_train=args.n_train, n_eval=args.n_eval,
                             n_val=args.n_val, horizon=args.horizon) for s in range(args.seeds)]
        agg, contrasts, secondary = summarize(per_seed)
        all_out[regime] = {"aggregate": agg, "contrasts": contrasts, "secondary": secondary,
                           "u4_selections": [ps["u4_selection"] for ps in per_seed],
                           "per_seed": per_seed, "runtime_s": time.time() - t0}
        print(f"=== regime={regime} ({time.time()-t0:.0f}s) ===")
        for name, a in agg.items():
            print(f"  {name:10s} J={a['J_mean']:.4f} +- {a['J_std']:.4f}")
        for cname, c in contrasts.items():
            print(f"  {cname:22s} dJ={c.get('dJ_mean', c.get('mean')):+.4f} CI95={c['ci95_users']}")

    commit, branch = git_info()
    payload = {"config": {"seeds": args.seeds, "n_eval": args.n_eval, "n_train": args.n_train,
                          "n_val": args.n_val, "regimes": args.regimes, "H": args.horizon,
                          "ials": vars(IALS_CFG),
                          "planner": {k: v for k, v in vars(PLANNER_CFG).items() if not callable(v)},
                          "decay_fixed": DECAY_FIXED, "u4_grid": U4_GRID,
                          "delta_j_min": DELTA_J_MIN},
               "git": {"commit": commit, "branch": branch},
               "results": all_out}
    out_dir = Path(os.environ.get("MFMDP_OUTPUT_ROOT", "./outputs")) / "h6"
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / "planning_results.json"
    path.write_text(json.dumps(payload, indent=2))
    print(f"-> {path}")


if __name__ == "__main__":
    main()
