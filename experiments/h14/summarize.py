"""Aggregate H14 run JSONs into a contrast table (seed-paired CIs).

Loads outputs/h14/<tag>_*.json, matches arms by (cell, dynamics arm), and prints:
- J per (rep, policy) with CI over seeds
- dJ_plan per rep: plan1-greedy, planK-greedy (paired over seeds)
- oracle regret per (rep, policy) vs the best true policy (planK if present else greedy)
- cross-rep contrasts at fixed policy (seed-paired)
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import re

import numpy as np


def load_runs(pattern: str) -> dict:
    runs = {}
    key_re = re.compile(r"N\d+_C\d+_d\d+_b[\d.]+_k[\d.]+")
    for path in glob.glob(pattern):
        d = json.load(open(path))
        name = os.path.basename(path)[:-5]
        m = key_re.search(name)
        if not m:
            continue
        cell = m.group(0)
        rest = name[m.end() + 1:]
        arm, rep_pol = rest.split("_", 1)
        if rep_pol.startswith("__true__"):
            rep, policy = "__true__", rep_pol[len("__true__") + 1:]
        else:
            rep, policy = rep_pol.rsplit("_", 1)
        runs[name] = {"tag": name[:m.start() - 1], "cell": cell, "arm": arm,
                      "rep": rep, "policy": policy,
                      "summary": d["summary"], "info": d.get("world_model_info", {}),
                      "gate": d.get("aliasing_gate", {})}
    return runs


def paired_ci(a: np.ndarray, b: np.ndarray) -> str:
    d = a - b
    if len(d) < 2:
        return f"{d.mean():+.4f} (n={len(d)})"
    se = d.std(ddof=1) / np.sqrt(len(d))
    return f"{d.mean():+.4f} [{d.mean()-1.96*se:+.4f}, {d.mean()+1.96*se:+.4f}]"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", required=True)
    ap.add_argument("--dir", default=os.path.join(os.path.dirname(__file__), "..", "..", "outputs", "h14"))
    args = ap.parse_args()
    runs = load_runs(os.path.join(args.dir, f"{args.tag}_*.json"))
    cells = sorted({r["cell"] for r in runs.values()})
    for cell in cells:
        arms = sorted({r["arm"] for r in runs.values() if r["cell"] == cell})
        for arm in arms:
            sub = {k: v for k, v in runs.items()
                   if v["cell"] == cell and v["arm"] == arm}
            if not sub:
                continue
            print(f"\n=== {cell} / {arm} ===")
            j = {}
            for k, v in sorted(sub.items()):
                ps = v["summary"]["per_seed_mean"]
                arr = np.array([ps[str(s)] for s in sorted(map(int, ps.keys()))])
                j[(v["rep"], v["policy"])] = arr
                auc = v["info"].get("val_auc", "-")
                print(f"  {v['rep']:12s} {v['policy']:6s} J={arr.mean():.4f} "
                      f"(se {arr.std(ddof=1)/np.sqrt(len(arr)):.4f}) auc={auc}")
            # dJ_plan per rep
            for rep in sorted({r for r, _ in j}):
                for pol, base in (("plan1", "greedy"), ("planK", "greedy")):
                    if (rep, pol) in j and (rep, base) in j:
                        print(f"  dJ_plan[{rep:12s} {pol}-{base}] {paired_ci(j[(rep, pol)], j[(rep, base)])}")
            # oracle reference
            ref = None
            for cand in (("__true__", "planK"), ("__true__", "greedy"),
                         ("__true", "planK"), ("__true", "greedy")):
                if cand in j:
                    ref = cand
                    break
            if ref:
                for (rep, pol), arr in sorted(j.items()):
                    if rep == "__true__":
                        continue
                    print(f"  regret[{rep:12s} {pol:6s} vs {ref[1]}] {paired_ci(j[ref], arr)}")
            # cross-rep at fixed policy
            pols = sorted({p for _, p in j})
            for pol in pols:
                reps = sorted({r for r, p in j if p == pol and r != "__true__"})
                for i in range(len(reps)):
                    for k_ in range(i + 1, len(reps)):
                        print(f"  X[{pol:6s}] {reps[k_]:12s}-{reps[i]:12s} {paired_ci(j[(reps[k_], pol)], j[(reps[i], pol)])}")


if __name__ == "__main__":
    main()
