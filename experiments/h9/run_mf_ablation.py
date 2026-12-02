"""Server runner for the H9 learned MF transition ablation (see H9_MF_EXECUTION.md)."""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import platform
import sys
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from mf_common import (ARMS, REGIMES, MFTruth, MFPlanner, evaluate_mf,
                        logged_trajectories, predictive_metrics, train_model)


def write_json(path: Path, payload: dict) -> None:
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def cell_name(regime: str, offset: float, seed: int) -> str:
    return f"{regime}_offset_{offset:+.1f}_seed_{seed}"


def run_cell(config: dict, regime: str, offset: float, seed: int) -> dict:
    start = time.time()
    name = cell_name(regime, offset, seed)
    directory = Path(config["output"]) / name
    directory.mkdir()
    write_json(directory / "status.json", {"status": "training"})
    env = MFTruth(seed, regime, offset)
    logs = logged_trajectories(env, config["train_users"], 1000 + seed)
    model, audit = train_model(logs, seed)
    validation = logged_trajectories(env, config["valid_users"], 10000 + seed)
    predictive = predictive_metrics(model, validation)
    write_json(directory / "transition_audit.json", audit)
    write_json(directory / "validation.json", predictive)
    np.savez_compressed(directory / "model.npz", V=model.V, log_pop=model.log_pop,
                        encoder_mean=model.encoder.mean, encoder_std=model.encoder.std,
                        response_w=model.response.weights, response_b=model.response.bias,
                        hazard_w=model.hazard.weights, hazard_b=model.hazard.bias,
                        q_logged=model.q_logged, q_true=env.q)
    print(f"[{name}] trained; raw legacy invalid fraction={audit['historical_invalid_fraction']:.3f}; response validation AUC={predictive['response']['auc']}", flush=True)
    metrics, raw = {}, {}

    def run_policy(key: str, planner: MFPlanner | None) -> None:
        write_json(directory / "status.json", {"status": "evaluating", "policy": key,
                                                "policies_completed": len(metrics)})
        rets, stats = evaluate_mf(env, model, planner, config["eval_users"], seed)
        raw[key], metrics[key] = rets, stats
        np.save(directory / f"returns_{key}.npy", rets)
        write_json(directory / "metrics_partial.json", metrics)
        print(f"[{name}] finished {key} ({time.time() - start:.1f}s elapsed)", flush=True)

    for q_mode in config["quality_modes"]:
        quality = model.q_logged if q_mode == "logged" else env.q
        for method in config["methods"]:
            for arm in ARMS:
                run_policy(f"{method}__{q_mode}__{arm}", MFPlanner(model, arm, quality, method, config["sims"]))
        run_policy(f"greedy__{q_mode}", MFPlanner(model, "S1_identity", quality, "greedy"))
    run_policy("true_model_depth2_reference", None)
    reference = raw["true_model_depth2_reference"]
    for key in metrics:
        metrics[key]["gap_to_privileged_depth2_reference"] = float(np.mean(reference - raw[key]))
    # This reference is not full-horizon optimal; gaps may be negative.
    np.savez_compressed(directory / "returns.npz", **raw)
    result = {"regime": regime, "offset": offset, "seed": seed, "directory": name,
              "audit": audit, "validation": predictive, "metrics": metrics,
              "runtime_s": time.time() - start}
    write_json(directory / "result.json", result)
    write_json(directory / "status.json", {"status": "completed", "policies_completed": len(metrics)})
    return result


def paired_ci(differences: np.ndarray, seed: int = 42, draws: int = 2000) -> dict:
    rng = np.random.default_rng(seed)
    n_seeds, n_users = differences.shape
    bootstrap = np.empty(draws)
    for b in range(draws):
        rows = rng.integers(n_seeds, size=n_seeds)
        cols = rng.integers(n_users, size=(n_seeds, n_users))
        bootstrap[b] = differences[rows[:, None], cols].mean()
    return {"mean": float(differences.mean()), "ci95": np.quantile(bootstrap, [.025, .975]).tolist(),
            "per_seed_mean": differences.mean(axis=1).tolist()}


def aggregate(cells: list[dict], config: dict) -> list[dict]:
    result = []
    for regime in config["regimes"]:
        for offset in config["offsets"]:
            group = sorted((c for c in cells if c["regime"] == regime and c["offset"] == offset),
                           key=lambda c: c["seed"])
            returns = []
            for cell in group:
                with np.load(Path(config["output"]) / cell["directory"] / "returns.npz") as archive:
                    returns.append({k: archive[k] for k in archive.files})
            means = {k: float(np.mean([r[k].mean() for r in returns])) for k in returns[0]}
            contrasts = {}
            for method in config["methods"]:
                for quality in config["quality_modes"]:
                    prefix = f"{method}__{quality}__"
                    for left, right in (("S1_identity", "S0_repaired_negative"),
                                        ("S1_identity", "positive_on_skip_control"),
                                        ("S2_skip_decay", "S1_identity")):
                        deltas = np.stack([r[prefix + left] - r[prefix + right] for r in returns])
                        contrasts[prefix + left + "_minus_" + right] = paired_ci(deltas)
            result.append({"regime": regime, "offset": offset, "J_means": means, "contrasts": contrasts})
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seeds", type=int, default=5)
    parser.add_argument("--train-users", type=int, default=2000)
    parser.add_argument("--valid-users", type=int, default=400)
    parser.add_argument("--eval-users", type=int, default=200)
    parser.add_argument("--sims", type=int, default=200)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--regimes", nargs="+", choices=REGIMES, default=list(REGIMES))
    parser.add_argument("--offsets", nargs="+", type=float, default=[-1.5, 0.])
    parser.add_argument("--quality-modes", nargs="+", choices=["logged", "true"], default=["logged", "true"])
    parser.add_argument("--methods", nargs="+", choices=["exact2", "mcts2"], default=["exact2", "mcts2"])
    args = parser.parse_args()
    if min(args.seeds, args.train_users, args.valid_users, args.eval_users, args.workers) < 1 or args.sims < 30:
        parser.error("Positive counts and at least 30 MCTS simulations required")
    args.output.mkdir(parents=True, exist_ok=False)
    config = vars(args).copy()
    config["output"] = str(args.output.resolve())
    config.update({"started_utc": datetime.now(timezone.utc).isoformat(),
                   "python": platform.python_version(), "numpy": np.__version__,
                   "scope": "learned iALS MF posterior and response/hazard heads, true Env-C returns",
                   "primary_contrast": "S1_identity minus S0_repaired_negative; raw historical S0 invalid",
                   "environment": {"H": 6, "gamma": .9, "dim": 16, "items": 30},
                   "mf": {"alpha": 10., "lam": .1, "iterations": 15, "engagements_only": True},
                   "source_sha256": {str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest()
                                     for folder in (ROOT / "src", ROOT / "experiments/h9") for p in folder.rglob("*.py")},
                   "protocol_sha256": hashlib.sha256((ROOT / "docs/H9_MF_EXECUTION.md").read_bytes()).hexdigest()})
    write_json(args.output / "config.json", config)
    tasks = [(r, o, s) for r in args.regimes for o in args.offsets for s in range(args.seeds)]
    start, cells = time.time(), []
    write_json(args.output / "status.json", {"status": "running", "completed": 0, "total": len(tasks)})
    print(f"H9 MF started: {len(tasks)} cells, workers={args.workers}, methods={args.methods}, sims={args.sims}", flush=True)
    try:
        with ProcessPoolExecutor(max_workers=args.workers) as executor:
            futures = {executor.submit(run_cell, config, *task): task for task in tasks}
            for future in as_completed(futures):
                cell = future.result()
                cells.append(cell)
                write_json(args.output / "status.json", {"status": "running", "completed": len(cells),
                                                         "total": len(tasks), "elapsed_s": time.time() - start})
                print(f"Completed {len(cells)}/{len(tasks)}: {cell['directory']}", flush=True)
        summary = aggregate(cells, config)
        write_json(args.output / "planning_results.json", {"aggregate": summary,
                   "cells": sorted(cells, key=lambda c: (c["regime"], c["offset"], c["seed"])),
                   "runtime_s": time.time() - start,
                   "scope_limit": "Synthetic MF evidence; raw historical S0 invalid; no real-data or cooldown claim"})
        lines = ["# H9 learned-MF transition ablation", "",
                 "The raw historical skip transition removes precision and is excluded from valid primary comparisons.",
                 "S0_repaired_negative adds positive precision for an observed negative; it is a corrected baseline.",
                 "The actual observer, model heads, reward proxy and candidate set are shared across arms.",
                 "True-quality controls are privileged; true-model depth-2 is not a full-horizon optimal oracle.",
                 "S2 is a fixed MF-space decay heuristic, not an identified true-preference drift model.",
                 "All comparisons are synthetic and exploratory; CIs are not multiplicity adjusted.", "",
                 "| Regime | Logit offset | Contrast | Paired delta J | 95% CI |", "|---|---|---|---|---|"]
        for row in summary:
            for contrast, values in row["contrasts"].items():
                lo, hi = values["ci95"]
                lines.append(f"| {row['regime']} | {row['offset']} | {contrast} | {values['mean']:.6f} | [{lo:.6f}, {hi:.6f}] |")
        (args.output / "REPORT.md").write_text("\n".join(lines) + "\n")
        write_json(args.output / "status.json", {"status": "completed", "completed": len(cells),
                                                 "total": len(tasks), "elapsed_s": time.time() - start})
        print(f"H9 MF completed in {time.time() - start:.1f}s", flush=True)
    except BaseException as exc:
        write_json(args.output / "status.json", {"status": "failed", "completed": len(cells),
                                                 "total": len(tasks), "error_type": type(exc).__name__})
        raise


if __name__ == "__main__":
    main()
