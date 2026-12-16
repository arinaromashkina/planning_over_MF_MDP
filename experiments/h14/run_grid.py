"""H14 grid driver: cells x dynamics arms x reps x policies.

Each (cell, arm, rep, policy) is one `run_env_f.py` subprocess writing its own JSON;
logs/models are not shared across reps (each arm retrains its world model on the
same cached logs — pairing comes from the seeded cell cache).

Pre-registered grid (design doc §3):
- arms: main {}, strong {sat_beta x2, sat_kappa x2}, stationary {0, 0} (+ GRU
  shuffle control on stationary only)
- reps: mf, mf_recency, mf_fatigue, mf_gru, gru_only (+ __true__ oracle)
- policies: greedy, plan1 everywhere; planK on {mf, mf_fatigue, mf_gru, __true__}

Usage:
  python experiments/h14/run_grid.py --configs configs/h14/env_f_small.yaml \
      --tag smoke --max-parallel 2
"""

from __future__ import annotations

import argparse
import copy
import json
import os
import subprocess
import sys
import time

import yaml

ROOT = os.path.join(os.path.dirname(__file__), "..", "..")
REPS = ["mf", "mf_recency", "mf_fatigue", "mf_gru", "gru_only"]
ARMS = {
    "main": {},
    "strong": {"sat_beta": 2.4, "sat_kappa": 0.30},
    "stationary": {"sat_beta": 0.0, "sat_kappa": 0.0,
                   "taste_alpha_pos": 0.0, "taste_alpha_neg": 0.0,
                   "taste_drift": 0.0},
}
# policies per rep (planK only where the question lives)
POLICIES = {
    "tierA": ["greedy", "plan1"],
    "tierB": ["planK"],
}
PLANK_REPS = ["mf", "mf_fatigue", "mf_gru"]  # + oracle


def cell_key(cfg: dict) -> str:
    e = cfg["env"]
    return (f"N{e['n_items']}_C{e['n_categories']}_d{e['dim']}"
            f"_b{e['sat_beta']}_k{e['sat_kappa']}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--configs", nargs="+", required=True)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--arms", nargs="+", default=list(ARMS))
    ap.add_argument("--reps", nargs="+", default=REPS)
    ap.add_argument("--policies", nargs="+", default=["greedy", "plan1"])
    ap.add_argument("--with-plank", action="store_true", help="add planK tier-B arms")
    ap.add_argument("--with-controls", action="store_true",
                    help="stationary-arm GRU shuffle control")
    ap.add_argument("--with-oracle", action="store_true")
    ap.add_argument("--max-parallel", type=int, default=2)
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--lock", default="default", help="lock name (watchdog)")
    args = ap.parse_args()

    import fcntl
    os.makedirs(os.path.join(ROOT, "outputs", "h14"), exist_ok=True)
    _lock = open(os.path.join(ROOT, "outputs", "h14", f".grid_{args.lock}.lock"), "w")
    try:
        fcntl.flock(_lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        print("[grid] already running")
        return

    jobs = []
    for cfg_path in args.configs:
        with open(cfg_path) as f:
            base = yaml.safe_load(f)
        for arm_name, overrides in ARMS.items():
            if arm_name not in args.arms:
                continue
            cfg = copy.deepcopy(base)
            cfg["env"].update(overrides)
            reps = list(args.reps)
            if args.with_controls and arm_name == "stationary":
                reps.append("mf_gru")  # control variant below via rep cfg
            for rep in reps:
                policies = list(args.policies)
                if args.with_plank and (rep in PLANK_REPS):
                    policies += POLICIES["tierB"]
                for pol in policies:
                    rep_cfg_extra = {}
                    if rep == "mf_gru" and args.with_controls and arm_name == "stationary":
                        # control run: separate output, encoder-order shuffle
                        rep_cfg_extra = {"gru_control": "shuffle"}
                        out_rep = "mf_gru_shuffle"
                    else:
                        out_rep = rep
                    cfg2 = copy.deepcopy(cfg)
                    cfg2.setdefault("rep", {}).update(rep_cfg_extra)
                    key = cell_key(cfg2)
                    out = os.path.join(
                        ROOT, "outputs", "h14",
                        f"{args.tag}_{key}_{arm_name}_{out_rep}_{pol}.json")
                    tmp = os.path.join(ROOT, "outputs", "h14", "_tmp",
                                       f"{args.tag}_{key}_{arm_name}_{out_rep}_{pol}.yaml")
                    jobs.append((cfg2, tmp, out, rep, pol))
        # oracle arms (per arm_name)
        if args.with_oracle:
            for arm_name, overrides in ARMS.items():
                if arm_name not in args.arms:
                    continue
                cfg = copy.deepcopy(base)
                cfg["env"].update(overrides)
                for true_pol in ("greedy", "planK"):
                    key = cell_key(cfg)
                    out = os.path.join(ROOT, "outputs", "h14",
                                       f"{args.tag}_{key}_{arm_name}__true_{true_pol}.json")
                    tmp = os.path.join(ROOT, "outputs", "h14", "_tmp",
                                       f"{args.tag}_{key}_{arm_name}__true_{true_pol}.yaml")
                    jobs.append((cfg, tmp, out, "__true__", true_pol))

    print(f"[grid] {len(jobs)} jobs")
    # fast jobs first, planK last: a slow 4-5h planK job must not block the
    # fast greedy/plan1/oracle results behind it (and watchdog restarts resume
    # with skip-existing).
    jobs.sort(key=lambda j: 1 if j[4] == "planK" else 0)
    running: list[tuple[subprocess.Popen, str]] = []
    done = 0
    for cfg, tmp, out, rep, pol in jobs:
        if os.path.exists(out):
            done += 1
            continue
        os.makedirs(os.path.dirname(tmp), exist_ok=True)
        with open(tmp, "w") as f:
            yaml.safe_dump(cfg, f)
        cmd = [sys.executable, os.path.join(ROOT, "experiments", "h14", "run_env_f.py"),
               "--config", tmp, "--kind", rep, "--policy", pol,
               "--true-policy", pol if rep == "__true__" else "greedy",
               "--out", out]
        if args.dry_run:
            print("DRY:", " ".join(cmd))
            continue
        while len(running) >= args.max_parallel:
            time.sleep(5)
            running = [(p, o) for p, o in running if p.poll() is None]
        log = out.replace(".json", ".log")
        with open(log, "w") as lf:
            p = subprocess.Popen(cmd, stdout=lf, stderr=subprocess.STDOUT)
        running.append((p, out))
        print(f"[launch] {os.path.basename(out)} (parallel={len(running)})", flush=True)
    for p, o in running:
        p.wait()
    print(f"[grid] finished; skipped existing={done}")


if __name__ == "__main__":
    main()
