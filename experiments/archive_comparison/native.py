"""Run the original archive pipeline; instrumentation only records predictions."""
from __future__ import annotations

import argparse
from dataclasses import asdict
import importlib
import json
from pathlib import Path
import time

import numpy as np

from common import archive_import, environment, finish_manifest, sha, source_hashes, write_json


def capture_run(experiment, inter, cfg):
    """Delegate every calculation to the original code and retain its output lists."""
    predictions = {method: [] for method in ("static", "greedy", "mcts")}
    old_static = experiment.baseline.static_topk
    old_greedy = experiment.baseline.sequential_greedy
    old_plan = experiment.MCTSPlanner.plan

    def static(*args, **kwargs):
        result = old_static(*args, **kwargs)
        predictions["static"].append(list(result))
        return result

    def greedy(*args, **kwargs):
        result = old_greedy(*args, **kwargs)
        predictions["greedy"].append(list(result))
        return result

    def plan(self, *args, **kwargs):
        result = old_plan(self, *args, **kwargs)
        predictions["mcts"].append(list(result))
        return result

    experiment.baseline.static_topk = static
    experiment.baseline.sequential_greedy = greedy
    experiment.MCTSPlanner.plan = plan
    try:
        result = experiment.run(inter, cfg, methods=("static", "greedy", "mcts"))
    finally:
        experiment.baseline.static_topk = old_static
        experiment.baseline.sequential_greedy = old_greedy
        experiment.MCTSPlanner.plan = old_plan
    return result, predictions


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--archive", required=True)
    p.add_argument("--dataset", choices=["ML-100k", "ML-1M", "KuaiRec", "YAMBDA-likes", "VK-archive"], required=True)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--output", required=True)
    p.add_argument("--users", type=int, default=150)
    args = p.parse_args()
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=False)
    started = time.monotonic()
    write_json(out / "status.json", {"stage": "loading_original_archive"})
    archive = archive_import(args.archive)
    experiment = importlib.import_module("mctsals.experiment")
    loaders = {"ML-100k": lambda: archive.datasets.load_movielens("100k"),
               "ML-1M": lambda: archive.datasets.load_movielens("1m"),
               "KuaiRec": lambda: archive.datasets.load_kuairec(download=False),
               "YAMBDA-likes": lambda: archive.datasets.load_yambda(download=False),
               "VK-archive": lambda: archive.datasets.load_vk_lsvd(download=False)}
    inter = loaders[args.dataset]()
    cfg = experiment.ExperimentConfig(factors=32 if args.dataset == "ML-100k" else 48,
                                     reg=.1, alpha=40, als_iters=10, K=10,
                                     n_test=5, max_users=args.users, seed=args.seed)
    cfg.mcts = archive.planner.MCTSConfig(n_iterations=400, expand_l=40, horizon=10,
                                        gamma=.95, value="dot", align_weight=.1,
                                        c_uct=.3, readout="blend", blend_beta=.4)
    # Config.seed remains the archive default0; search without rollout is deterministic.
    config = {"arguments": vars(args), "experiment": asdict(cfg), "environment": environment(),
              "sources": source_hashes(), "archive_source_hashes": json.loads(
                  (Path(__file__).resolve().parents[2] / "research/archive_comparison/archive_source_hashes.json").read_text()),
              "data": {"users": inter.n_users, "items": inter.n_items, "positive_events": len(inter.df)},
              "scope": "Original static/greedy/MCTS, no CatBoost or rollout extensions",
              "instrumentation": "Wrappers save returned rankings; all calculations delegate to archive"}
    data_base = Path(args.archive) / "data"
    if args.dataset.startswith("ML-"):
        raw_files = [data_base / "movielens" / ("ml-100k.zip" if args.dataset == "ML-100k" else "ml-1m.zip")]
    else:
        folder = {"KuaiRec": "kuairec", "YAMBDA-likes": "yambda", "VK-archive": "vk_lsvd"}[args.dataset]
        raw_files = [x for x in (data_base / folder).rglob("*") if x.is_file() and x.suffix in (".gz", ".csv", ".parquet")]
    config["data_sources"] = {str(x): sha(x) for x in raw_files}
    write_json(out / "config.json", config)
    print(f"native {args.dataset} seed{args.seed}: {config['data']}", flush=True)
    write_json(out / "status.json", {"stage": "original_training_and_evaluation"})
    result, predictions = capture_run(experiment, inter, cfg)
    train, targets = archive.datasets.leave_last_n_split(inter, n_test=5)
    history = archive.datasets.user_history(train)
    users = list(targets)
    np.random.default_rng(args.seed).shuffle(users)
    users = [u for u in users[:args.users] if history.get(u)]
    with (out / "test_rankings.jsonl").open("w") as f:
        for method, rankings in predictions.items():
            assert len(rankings) == len(users) == len(result["rows"][method])
            for user, ranking, metrics in zip(users, rankings, result["rows"][method]):
                assert len(ranking) == len(set(ranking)) and not set(ranking) & set(history[user])
                f.write(json.dumps({"user": int(user), "method": method, "ranking": ranking,
                                    "targets": sorted(set(int(i) for i in targets[user])),
                                    "recall": metrics["recall@k"], "ndcg": metrics["ndcg@k"]}) + "\n")
    np.save(out / "factors.npy", result["model"].item_factors)
    write_json(out / "test_metrics.json", {method: {"recall": values["recall@k"], "ndcg": values["ndcg@k"],
                                                   "n_users": len(users)} for method, values in result["aggregate"].items()})
    write_json(out / "original_aggregate.json", result["aggregate"])
    write_json(out / "status.json", {"stage": "completed", "elapsed_s": time.monotonic() - started})
    finish_manifest(out)
    print(f"completed {args.dataset}: {time.monotonic()-started:.1f}s", flush=True)


if __name__ == "__main__":
    main()
