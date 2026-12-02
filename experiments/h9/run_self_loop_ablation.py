"""H9 Env-S mechanism check, reusing existing stochastic MCTS and skip identity.

This is NOT a learned-MF experiment. S0 == S1 here by audit; forced-positive is
explicitly a negative control. See docs/H9_EXECUTION.md for the frozen protocol.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict
from datetime import datetime, timezone
import hashlib
import json
import platform
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from common import TransitionControl, evaluate, exact_evaluate, exact_policy, mcts_policy


def write_json(path: Path, payload: dict) -> None:
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def run_cell(task: tuple) -> dict:
    offset, drift, seed, sims, users, output = task
    start = time.time()
    truth = TransitionControl(offset, drift)
    models = {"S0_current": TransitionControl(offset),
              "positive_on_skip_control": TransitionControl(offset, drift, force_positive=True)}
    if drift:
        models["S2_time_drift"] = TransitionControl(offset, drift)
    policies, search = {}, {}
    for name, model in models.items():
        policies[name], search[name] = mcts_policy(model, sims, seed)
    policies["S1_identity"] = policies["S0_current"]
    search["S1_identity"] = {"alias_of": "S0_current", "reason": "existing implementation is identity"}
    if not drift:
        policies["S2_time_drift"] = policies["S0_current"]
        search["S2_time_drift"] = {"alias_of": "S0_current", "reason": "zero time drift"}
    policies["S4_oracle"], oracle_v = exact_policy(truth)
    metrics, raw = {}, {}
    for name, policy in policies.items():
        rets, metrics[name] = evaluate(truth, policy, users, seed + 100000)
        exact_j = float(exact_evaluate(truth, policy)[0, 0, 0])
        metrics[name]["exact_J"] = exact_j
        metrics[name]["exact_oracle_regret"] = float(oracle_v[0, 0, 0] - exact_j)
        assert metrics[name]["exact_oracle_regret"] >= -1e-10
        raw[name] = rets
    stem = f"offset_{offset:+.1f}_drift_{drift:.2f}_seed_{seed}"
    np.savez_compressed(Path(output) / f"{stem}.npz", **raw,
                        **{f"policy_{k}": v for k, v in policies.items()})
    result = {"offset": offset, "drift": drift, "seed": seed, "metrics": metrics,
              "search": search, "returns_file": f"{stem}.npz", "runtime_s": time.time() - start}
    write_json(Path(output) / f"{stem}.json", result)
    return result


def aggregate(cells: list[dict], output: Path, boots: int = 2000) -> list[dict]:
    results = []
    for offset, drift in sorted({(x["offset"], x["drift"]) for x in cells}):
        group = sorted((x for x in cells if (x["offset"], x["drift"]) == (offset, drift)),
                       key=lambda x: x["seed"])
        contrasts = {}
        for left, right in (("S1_identity", "S0_current"),
                            ("S1_identity", "positive_on_skip_control"),
                            ("S2_time_drift", "positive_on_skip_control"),
                            ("S2_time_drift", "S0_current")):
            deltas = []
            for cell in group:
                with np.load(output / cell["returns_file"]) as data:
                    deltas.append(data[left] - data[right])
            delta = np.stack(deltas)
            rng = np.random.default_rng(841)
            samples = np.empty(boots)
            for b in range(boots):
                seeds = rng.integers(len(delta), size=len(delta))
                users = rng.integers(delta.shape[1], size=(len(delta), delta.shape[1]))
                samples[b] = delta[seeds[:, None], users].mean()
            contrasts[f"{left}_minus_{right}"] = {
                "mean": float(delta.mean()), "paired_hierarchical_ci95": np.quantile(samples, [.025, .975]).tolist(),
                "exact_mean": float(np.mean([x["metrics"][left]["exact_J"] - x["metrics"][right]["exact_J"] for x in group]))}
        results.append({"offset": offset, "drift": drift, "contrasts": contrasts,
                        "means": {name: {metric: float(np.mean([x["metrics"][name][metric] for x in group]))
                                         for metric in ("J_mean", "exact_J", "exact_oracle_regret")}
                                  for name in group[0]["metrics"]}})
    return results


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--seeds", type=int, default=5)
    parser.add_argument("--sims", type=int, default=1000)
    parser.add_argument("--users", type=int, default=2000)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--offsets", nargs="+", type=float, default=[-1.5, 0.0, 1.5])
    parser.add_argument("--drifts", nargs="+", type=float, default=[0.0, 0.15])
    args = parser.parse_args()
    if min(args.seeds, args.users, args.workers) < 1 or args.sims < 20:
        parser.error("positive counts and at least 20 simulations are required")
    args.output.mkdir(parents=True, exist_ok=False)
    start = time.time()
    config = vars(args).copy()
    config["output"] = str(args.output.resolve())
    config.update({"started_utc": datetime.now(timezone.utc).isoformat(),
                   "python": platform.python_version(), "numpy": np.__version__,
                   "environment": asdict(TransitionControl().cfg),
                   "scope": "controlled Env-S mechanism ablation; not learned MF",
                   "source_sha256": {str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest()
                                     for folder in (ROOT / "src", ROOT / "experiments/h9") for p in folder.rglob("*.py")}})
    write_json(args.output / "config.json", config)
    tasks = [(o, d, s, args.sims, args.users, str(args.output))
             for o in args.offsets for d in args.drifts for s in range(args.seeds)]
    cells = []
    write_json(args.output / "status.json", {"status": "running", "completed": 0, "total": len(tasks)})
    print(f"H9 started: {len(tasks)} cells, {args.workers} workers, {args.sims} simulations/decision", flush=True)
    try:
        with ProcessPoolExecutor(max_workers=args.workers) as executor:
            futures = {executor.submit(run_cell, task): task for task in tasks}
            for future in as_completed(futures):
                result = future.result()
                cells.append(result)
                write_json(args.output / "status.json", {"status": "running", "completed": len(cells),
                                                         "total": len(tasks), "elapsed_s": time.time() - start})
                print(f"[{len(cells)}/{len(tasks)}] offset={result['offset']} drift={result['drift']} seed={result['seed']} ({result['runtime_s']:.1f}s)", flush=True)
        summary = aggregate(cells, args.output)
        write_json(args.output / "planning_results.json", {"aggregate": summary,
                   "cells": sorted(cells, key=lambda x: (x["offset"], x["drift"], x["seed"])),
                   "verdict": "ALREADY_IMPLEMENTED_IN_ENV_S; MF_GENERALIZATION_NOT_TESTED",
                   "runtime_s": time.time() - start})
        lines = ["# H9 Env-S mechanism ablation", "",
                 "Verdict: self-loop already exists in Env-S (S0 = S1). No duplicate transition was added.",
                 "The forced-positive control is deliberately misspecified; it is not the current baseline.",
                 "Learned MF planning and cooldown re-exposure were not evaluated in this run.",
                 "", "All arms use identical response/reward/hazard, H=6, gamma=0.9 and all-item candidates.",
                 "Repeated exposures are permitted in all arms, consume time, and face termination.",
                 "S4 is exact DP; stochastic arms have matched simulations. CIs resample seeds then paired users.",
                 "Synthetic evidence only; probabilities are known (no learned-response calibration claim).", "",
                 "| Logit offset | Drift | Contrast | Paired delta J | 95% CI |", "|---|---|---|---|---|"]
        for row in summary:
            for name, contrast in row["contrasts"].items():
                lo, hi = contrast["paired_hierarchical_ci95"]
                lines.append(f"| {row['offset']} | {row['drift']} | {name} | {contrast['mean']:.6f} | [{lo:.6f}, {hi:.6f}] |")
        (args.output / "REPORT.md").write_text("\n".join(lines) + "\n")
        write_json(args.output / "status.json", {"status": "completed", "completed": len(cells),
                                                 "total": len(tasks), "elapsed_s": time.time() - start})
        print(f"H9 completed in {time.time() - start:.1f}s", flush=True)
    except BaseException as exc:
        write_json(args.output / "status.json", {"status": "failed", "completed": len(cells),
                                                 "total": len(tasks), "error_type": type(exc).__name__})
        raise


if __name__ == "__main__":
    main()
