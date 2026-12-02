"""Train one multi-budget scheduler per seed and test on unseen Env-S catalogs."""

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
sys.path.insert(0, str(ROOT))
from mf_mdp.planning.budget_mcts import Scheduler, search
from experiments.h10.common import World, LoggedValue, fit_value


def write_json(path: Path, payload: dict) -> None:
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def compile_policy(world: World, leaf: LoggedValue, budget: int, method: str,
                   scheduler: Scheduler | None, seed: int) -> tuple[np.ndarray, dict]:
    policy = np.zeros((world.horizon, 12), dtype=int)
    cache_start = time.perf_counter()
    cached = leaf.table(world)
    cache_time = time.perf_counter() - cache_start
    rows = []
    for t in range(world.horizon):
        for state in range(12):
            rng = np.random.default_rng(np.random.SeedSequence([seed, t, state]))
            result = search(world, cached, state, t, budget, rng, method, scheduler)
            policy[t, state] = result.action
            rows.append(result.stats)
    stats = {k + "_mean": float(np.mean([r[k] for r in rows])) for k in
             ("transition_calls", "new_nodes", "leaf_calls", "scheduler_calls", "stop_calls",
              "simulations", "max_depth", "latency_s")}
    stats["latency_p95_s"] = float(np.quantile([r["latency_s"] for r in rows], .95))
    stats["calls_by_depth"] = [sum(r["calls_by_depth"][d] if d < len(r["calls_by_depth"]) else 0
                                    for r in rows) for d in range(world.horizon)]
    stats["transition_calls_min"] = min(r["transition_calls"] for r in rows)
    stats["transition_calls_max"] = max(r["transition_calls"] for r in rows)
    stats["shared_value_table_setup_s"] = cache_time
    stats["shared_value_table_predictions"] = world.horizon * 12
    assert stats["transition_calls_min"] == stats["transition_calls_max"] == budget
    return policy, stats


def train_episode(world: World, cached, scheduler: Scheduler, budget: int, state: int,
                  draws: np.ndarray, search_seed: int) -> tuple[float, np.ndarray]:
    rng = np.random.default_rng(search_seed)
    total, score = 0., np.zeros_like(scheduler.weights)
    for t in range(world.horizon):
        plan = search(world, cached, state, t, budget, rng, "learned", scheduler)
        score += plan.score_gradient
        reward, terminal, state = world.paired_step(state, plan.action, draws[t])
        total += world.gamma ** t * reward
        if terminal:
            break
    return total, score


def train_scheduler(worlds: list[World], validation: list[World], leaf: LoggedValue,
                    seed: int, batches: int, group_size: int, conditioned: bool,
                    directory: Path, validate_every: int) -> tuple[Scheduler, dict]:
    rng = np.random.default_rng(seed)
    scheduler = Scheduler(budget_conditioned=conditioned)
    best_weights = scheduler.weights.copy()
    adam_m = np.zeros(36)
    adam_v = np.zeros(36)
    history = []
    best_validation, best_batch = -np.inf, 0
    start = time.perf_counter()
    cached = [leaf.table(w) for w in worlds]
    for batch in range(batches + 1):
        if batch == 0 or batch % validate_every == 0 or batch == batches:
            scores = []
            for world in validation:
                for budget in (16, 64):
                    policy, _ = compile_policy(world, leaf, budget, "learned", scheduler, seed + 900000)
                    scores.append(float(world.exact(policy)[1][0].mean()))
            score = float(np.mean(scores))
            history.append({"batch": batch, "validation_exact_J": score})
            if score > best_validation:
                best_validation, best_batch = score, batch
                best_weights = scheduler.weights.copy()
                np.savez(directory / "best.npz", weights=best_weights, budget_conditioned=conditioned)
            write_json(directory / "status.json", {"stage": "training", "batch": batch, "total": batches,
                       "best_batch": best_batch, "best_validation_J": best_validation,
                       "elapsed_s": time.perf_counter() - start})
            write_json(directory / "history.json", {"validation": history})
        if batch == batches:
            break
        index = int(rng.integers(len(worlds)))
        world = worlds[index]
        budget = int(rng.choice([8, 16, 32, 64]))
        state = int(rng.integers(12))
        draws = rng.random((world.horizon, 3))
        rewards, gradients = [], []
        for _ in range(group_size):
            reward, grad = train_episode(world, cached[index], scheduler, budget, state, draws,
                                         int(rng.integers(2**31)))
            rewards.append(reward)
            gradients.append(grad)
        rewards = np.array(rewards)
        # Leave-one-out baseline: independent of this replica's schedule, conditional
        # on shared task and environmental noise. No DP target or test-world labels.
        baseline = (rewards.sum() - rewards) / (group_size - 1)
        gradient = np.mean((rewards - baseline)[:, None] * np.stack(gradients), axis=0)
        norm = np.linalg.norm(gradient)
        gradient *= min(1., 5. / max(norm, 1e-12))
        step = batch + 1
        adam_m = .9 * adam_m + .1 * gradient
        adam_v = .999 * adam_v + .001 * gradient**2
        scheduler.weights += .01 * (adam_m / (1 - .9**step)) / (np.sqrt(adam_v / (1 - .999**step)) + 1e-8)
    np.savez(directory / "last.npz", weights=scheduler.weights, budget_conditioned=conditioned)
    scheduler.weights = best_weights
    result = {"best_batch": best_batch, "best_validation_J": best_validation,
              "batches": batches, "episodes": batches * group_size,
              "training_budgets": [8, 16, 32, 64], "runtime_s": time.perf_counter() - start,
              "validation": history, "weight_norm": float(np.linalg.norm(best_weights))}
    write_json(directory / "status.json", {"stage": "completed", **result})
    return scheduler, result


def paired_returns(world: World, policy: np.ndarray, users: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    returns = np.zeros(users)
    for user in range(users):
        state = int(rng.integers(12))
        draws = rng.random((world.horizon, 3))
        for t in range(world.horizon):
            reward, terminal, state = world.paired_step(state, int(policy[t, state]), draws[t])
            returns[user] += world.gamma ** t * reward
            if terminal:
                break
    return returns


def run_seed(config: dict, seed: int) -> dict:
    directory = Path(config["output"]) / f"seed_{seed}"
    directory.mkdir()
    started = time.perf_counter()
    # World seed ranges are disjoint, fixed across training replicates. Train/test
    # randomness is not inferred from the repository's historical fixed catalog.
    train_worlds = [World(1000 + k) for k in range(config["train_worlds"])]
    val_worlds = [World(20000 + k) for k in range(config["validation_worlds"])]
    test_worlds = [World(40000 + k) for k in range(config["test_worlds"])]
    leaf, leaf_metrics = fit_value(train_worlds, config["value_trajectories"], 100000 + seed)
    np.savez(directory / "value.npz", weights=leaf.weights)
    schedulers, training = {}, {}
    for name, conditioned in (("learned", True), ("budget_blind", False)):
        subdir = directory / name
        subdir.mkdir()
        write_json(directory / "status.json", {"stage": "training", "active": name})
        schedulers[name], training[name] = train_scheduler(
            train_worlds, val_worlds, leaf, 200000 + seed, config["batches"],
            config["group_size"], conditioned, subdir, config["validate_every"])
    schedulers["untrained"] = Scheduler()
    rows, raw, policies = [], {}, {}
    for world_index, world in enumerate(test_worlds):
        oracle, oracle_v = world.exact()
        refs = {"oracle": oracle,
                "greedy": np.tile(world.expected.argmax(axis=1), (world.horizon, 1))}
        refs["uct_high"], high_stats = compile_policy(world, leaf, config["high_budget"], "uct", None,
                                                    300000 + seed * 100 + world_index)
        for budget in config["budgets"]:
            write_json(directory / "status.json", {"stage": "evaluation", "world": world_index,
                       "total_worlds": len(test_worlds), "budget": budget})
            all_policies, stats = dict(refs), {"uct_high": high_stats}
            for name in ("uct", "uniform", "learned", "budget_blind", "untrained"):
                all_policies[name], stats[name] = compile_policy(
                    world, leaf, budget, name if name in {"uct", "uniform"} else "learned",
                    schedulers.get(name), 300000 + seed * 100 + world_index)
            metrics = {}
            for name, policy in all_policies.items():
                v = world.exact(policy)[1]
                j = float(v[0].mean())
                regret = float(oracle_v[0].mean() - j)
                assert regret >= -1e-10
                key = f"w{world_index}_b{budget}_{name}"
                returns = paired_returns(world, policy, config["users"], 400000 + seed * 100 + world_index)
                raw[key] = returns
                policies[key] = policy
                metrics[name] = {"exact_J": j, "exact_J_initial_0": float(v[0, 0]),
                                 "oracle_regret": regret, "sample_J": float(returns.mean()),
                                 "high_budget_agreement": float(np.mean(policy == refs["uct_high"]))}
            rows.append({"world": world_index, "world_seed": world.seed, "offset": world.offset,
                         "budget": budget, "metrics": metrics, "search": stats})
            write_json(directory / "partial_results.json", {"rows": rows})
        np.savez_compressed(directory / "returns.npz", **raw)
        np.savez_compressed(directory / "policies.npz", **policies)
    result = {"seed": seed, "leaf": leaf_metrics, "training": training, "rows": rows,
              "runtime_s": time.perf_counter() - started}
    write_json(directory / "results.json", result)
    write_json(directory / "status.json", {"stage": "completed", "runtime_s": result["runtime_s"]})
    return result


def bootstrap(delta: np.ndarray, seed: int = 913, draws: int = 2000) -> list[float]:
    """Paired crossed bootstrap: independently resample seeds and shared test worlds."""
    rng = np.random.default_rng(seed)
    values = []
    for _ in range(draws):
        seeds = rng.integers(delta.shape[0], size=delta.shape[0])
        worlds = rng.integers(delta.shape[1], size=delta.shape[1])
        values.append(delta[seeds[:, None], worlds].mean())
    return np.quantile(values, [.025, .975]).tolist()


def aggregate(cells: list[dict], config: dict) -> dict:
    budgets = config["budgets"]
    methods = list(cells[0]["rows"][0]["metrics"])
    arrays = {name: np.array([[[next(r for r in cell["rows"] if r["world"] == w and r["budget"] == b)
                                        ["metrics"][name]["exact_J"] for b in budgets]
                                      for w in range(config["test_worlds"])] for cell in cells]) for name in methods}
    results = []
    for bi, budget in enumerate(budgets):
        contrasts = {}
        for reference in ("uct", "uniform", "budget_blind", "untrained"):
            d = arrays["learned"][:, :, bi] - arrays[reference][:, :, bi]
            contrasts[reference] = {"delta_exact_J": float(d.mean()), "ci95": bootstrap(d)}
        results.append({"budget": budget, "seen_in_training": budget in [8, 16, 32, 64],
                        "means": {m: float(arrays[m][:, :, bi].mean()) for m in methods},
                        "learned_minus": contrasts})
    trained = [i for i, b in enumerate(budgets) if b in [8, 16, 32, 64]]
    d = (arrays["learned"] - arrays["uct"])[:, :, trained].mean(axis=2)
    primary = {"delta_exact_J": float(d.mean()), "ci95": bootstrap(d),
               "definition": "learned minus UCT, equally weighted training budgets and unseen test catalogs"}
    ablations = {}
    for reference in ("budget_blind", "untrained"):
        delta = (arrays["learned"] - arrays[reference])[:, :, trained].mean(axis=2)
        ablations[reference] = {"delta_exact_J": float(delta.mean()), "ci95": bootstrap(delta)}
    # A single planned primary contrast; per-budget and ablation CIs exploratory.
    verdict = "SUPPORTED_IN_CONTROLLED_ENV_S" if primary["ci95"][0] > 0 else (
        "NEGATIVE_IN_CONTROLLED_ENV_S" if primary["ci95"][1] < 0 else "INCONCLUSIVE_IN_CONTROLLED_ENV_S")
    if len(cells) < 3 or config["test_worlds"] < 2:
        verdict = "SMOKE_ONLY_NOT_INFERENTIAL"
    return {"primary": primary, "ablations": ablations, "budgets": results, "verdict": verdict,
            "scope": "known-model randomized Env-S; no learned-MF or real-user claim"}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    for name, default in (("seeds", 5), ("workers", 2), ("batches", 240), ("group-size", 4),
                          ("train-worlds", 64), ("validation-worlds", 3), ("test-worlds", 8),
                          ("value-trajectories", 12000), ("validate-every", 40), ("users", 1000),
                          ("high-budget", 512)):
        parser.add_argument("--" + name, type=int, default=default)
    parser.add_argument("--budgets", nargs="+", type=int, default=[8, 16, 24, 32, 48, 64])
    args = parser.parse_args()
    config = vars(args).copy()
    if any(v < 1 for v in config.values() if isinstance(v, int)) or args.group_size < 2:
        parser.error("counts must be positive; group-size must be at least two")
    if any(b < 1 for b in args.budgets) or len(set(args.budgets)) != len(args.budgets):
        parser.error("budgets must be positive and unique")
    if not set(args.budgets) & {8, 16, 32, 64}:
        parser.error("include at least one primary training budget")
    if args.train_worlds >= 19000 or args.validation_worlds >= 20000:
        parser.error("world seed partitions would overlap")
    args.output.mkdir(parents=True, exist_ok=False)
    config["output"] = str(args.output.resolve())
    config.update({"started_utc": datetime.now(timezone.utc).isoformat(),
                   "python": platform.python_version(), "numpy": np.__version__,
                   "budget_unit": "one stochastic simulator transition call, including revisits",
                   "source_sha256": {str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest()
                     for folder in (ROOT / "src", ROOT / "experiments/h10") for p in folder.rglob("*.py")}})
    write_json(args.output / "config.json", config)
    start, cells = time.perf_counter(), []
    write_json(args.output / "status.json", {"status": "running", "completed": 0, "total": args.seeds})
    print(f"H10 started: {args.seeds} seeds, {args.workers} workers, budgets {args.budgets}", flush=True)
    try:
        with ProcessPoolExecutor(max_workers=args.workers) as executor:
            futures = [executor.submit(run_seed, config, seed) for seed in range(args.seeds)]
            for future in as_completed(futures):
                result = future.result()
                cells.append(result)
                write_json(args.output / "status.json", {"status": "running", "completed": len(cells),
                           "total": args.seeds, "elapsed_s": time.perf_counter() - start})
                print(f"Seed {result['seed']} completed in {result['runtime_s']:.1f}s", flush=True)
        summary = aggregate(sorted(cells, key=lambda x: x["seed"]), config)
        write_json(args.output / "results.json", summary)
        lines = ["# H10 budget-aware adaptive MCTS", "", summary["verdict"], "", summary["scope"], "",
                 f"Primary delta J: {summary['primary']['delta_exact_J']:.6f}; crossed-bootstrap CI95 {summary['primary']['ci95']}",
                 "", "B counts all transition samples, including revisits. Value leaves are shared V_logging.",
                 "A gain over UCT alone does not establish a benefit from budget conditioning.",
                 "Per-budget contrasts are exploratory; latency includes scheduler overhead.", "",
                 "| B | Learned J | UCT J | Delta J [95% CI] |", "|---|---|---|---|"]
        for row in summary["budgets"]:
            contrast = row["learned_minus"]["uct"]
            lines.append(f"| {row['budget']} | {row['means']['learned']:.6f} | {row['means']['uct']:.6f} | "
                         f"{contrast['delta_exact_J']:+.6f} {contrast['ci95']} |")
        lines += ["", "## Ablations (training budgets, exploratory)", ""]
        for reference, contrast in summary["ablations"].items():
            lines.append(f"Learned minus {reference}: {contrast['delta_exact_J']:+.6f}; CI95 {contrast['ci95']}")
        (args.output / "REPORT.md").write_text("\n".join(lines) + "\n")
        write_json(args.output / "status.json", {"status": "completed", "completed": len(cells),
                   "total": args.seeds, "elapsed_s": time.perf_counter() - start})
        print(summary["verdict"], flush=True)
    except BaseException as exc:
        write_json(args.output / "status.json", {"status": "failed", "completed": len(cells),
                   "total": args.seeds, "error_type": type(exc).__name__})
        raise


if __name__ == "__main__":
    main()
