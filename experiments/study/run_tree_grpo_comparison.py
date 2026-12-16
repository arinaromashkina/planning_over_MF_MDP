"""Evaluate fixed-budget tree baselines on the exact saved GRPO validation cohort."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import time

import numpy as np
import pandas as pd

from common import code_hashes, complete_manifest, environment, sha, write_json
from mf_mdp.study.data import history_for_root, load_events, split_events
from mf_mdp.study.ials import Confidence, FactorSpace
from mf_mdp.study.metrics import ranking_metrics, stable_rank
from mf_mdp.study.planning import optimistic_mcts
from verify_confidence import verify


def read_reference(path: Path) -> tuple[dict, dict[str, pd.DataFrame]]:
    manifest = json.loads((path / "manifest.json").read_text())
    assert manifest["status"] == "completed"
    assert json.loads((path / "verification.json").read_text())["status"] == "passed"
    expected = {r["path"]: r["sha256"] for r in manifest["outputs"]}
    files = ["metrics", "rankings", "targets", "candidates"]
    for name in files:
        assert sha(path / f"{name}.parquet") == expected[f"{name}.parquet"]
    return manifest, {name: pd.read_parquet(path / f"{name}.parquet") for name in files}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--batch", required=True)
    parser.add_argument("--dataset", choices=["ML-1M", "KuaiRec"], required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--max-roots", type=int, help="Smoke only; omit for full cohort")
    args = parser.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=False)
    started = time.monotonic()
    references = {}
    manifests = {}
    for seed in [17, 41, 97]:
        path = Path(args.batch) / f"grpo_{args.dataset}_GTS_{seed}"
        manifests[seed], references[seed] = read_reference(path)
    config = manifests[17]["config"]
    first = references[17]
    sort_keys = {"candidates": ["root_id", "rank"], "targets": ["root_id", "item_key"]}
    for seed in [41, 97]:
        for key in ["data", "dataset", "protocol", "factors"]:
            assert manifests[seed]["config"][key] == config[key], key
        for name, keys in sort_keys.items():
            pd.testing.assert_frame_equal(
                first[name].sort_values(keys).reset_index(drop=True),
                references[seed][name].sort_values(keys).reset_index(drop=True),
            )
    assert config["protocol"] == "GTS"
    assert config["dataset"] == args.dataset
    assert sha(config["factors"]) == manifests[17]["factor_file_sha256"]
    factors = np.load(config["factors"])
    space = FactorSpace(factors["V"], .1, factors["items"])
    mapping = {int(key): i for i, key in enumerate(space.item_keys)}
    events = load_events(config["data"], args.dataset)
    split = split_events(events, "GTS")
    assert split.id == manifests[17]["split_id"]
    roots_by_id = {root.root_id: root for root in split.roots("V")}
    root_ids = sorted(first["metrics"].root_id.unique())
    if args.max_roots is not None:
        assert args.max_roots > 0
        root_ids = root_ids[:args.max_roots]
    targets = first["targets"].groupby("root_id").item_key.apply(set).to_dict()
    pools = first["candidates"].sort_values("rank").groupby("root_id").item_key.apply(list).to_dict()
    reference_rankings = {
        (seed, method, root): frame.sort_values("rank").item_key.tolist()
        for seed, ref in references.items()
        for (method, root), frame in ref["rankings"].groupby(["method_id", "root_id"])
        if method in ["Static-dot", "Static-cos"]
    }
    confidence = Confidence("C3")
    rankings, metrics, timings, counters = [], [], [], []
    status = {"stage": "ranking", "dataset": args.dataset, "total": len(root_ids),
              "completed": 0, "full_cohort": args.max_roots is None}
    write_json(out / "status.json", status)
    for j, root_id in enumerate(root_ids):
        root = roots_by_id[root_id]
        assert root.targets == targets[root_id]
        assert set(pools[root_id]).isdisjoint(set(events.item[root.prefix].tolist()))
        pool = np.array([mapping[int(item)] for item in pools[root_id]], dtype=int)
        hist, strengths = history_for_root(events, root.prefix, mapping)
        state = space.from_history(hist, confidence, strengths)
        values = space.score_many(state, pool, confidence)
        outputs = {
            "Static-dot": stable_rank(pool, values["dot"], 10),
            "Static-cos": stable_rank(pool, values["cos"], 10),
            "Plan1-cos": stable_rank(pool, values["cos"] + .1 / (1 + abs(values["self_shift"])), 10),
        }
        tic = time.perf_counter_ns()
        outputs["PlanK-study"], counts = optimistic_mcts(
            space, state, pool, confidence, k=10, depth=3, paths=128, width=20, gamma=.95, eta=.1)
        timings.append({"root_id": root_id, "method_id": "PlanK-study",
                        "duration_ns": time.perf_counter_ns() - tic,
                        "scope": "tree_given_state_and_pool"})
        counters.append({"root_id": root_id, **{k: v for k, v in counts.items() if k != "root_visits"}})
        for method, recs in outputs.items():
            keys = [int(space.item_keys[i]) for i in recs]
            assert len(keys) == len(set(keys)) and set(keys) <= set(pools[root_id])
            if method in ["Static-dot", "Static-cos"]:
                for seed in [17, 41, 97]:
                    assert keys == reference_rankings[(seed, method, root_id)], (seed, method, root_id)
            result = ranking_metrics(keys, root.targets, pool=set(pools[root_id]))
            metrics.append({"root_id": root_id, "user_key": root.user, "seed": 17,
                            "method_id": method, **result})
            rankings.extend({"root_id": root_id, "user_key": root.user, "seed": 17,
                             "method_id": method, "rank": rank + 1, "item_key": key}
                            for rank, key in enumerate(keys))
        if (j + 1) % 25 == 0 or j + 1 == len(root_ids):
            status.update(completed=j + 1, elapsed_seconds=time.monotonic() - started)
            write_json(out / "status.json", status)
            print(f"{args.dataset}: {j + 1}/{len(root_ids)}", flush=True)

    frame = pd.DataFrame(metrics)
    frame.to_parquet(out / "metrics.parquet", index=False)
    pd.DataFrame(rankings).to_parquet(out / "rankings.parquet", index=False)
    for name in ["targets", "candidates"]:
        first[name][first[name].root_id.isin(root_ids)].to_parquet(out / f"{name}.parquet", index=False)
    summary = frame.groupby("method_id")[["recall", "ndcg"]].mean().reset_index()
    summary.insert(0, "dataset", args.dataset)
    summary["users"] = frame.user_key.nunique()
    summary["factor_seed"] = 17
    summary.to_csv(out / "summary.csv", index=False)
    pd.DataFrame(timings).to_csv(out / "timings.csv", index=False)
    pd.DataFrame(counters).to_csv(out / "search_counters.csv", index=False)
    # Average the three fitted policy seeds within each user before paired bootstrap.
    policies = pd.concat([r["metrics"] for r in references.values()], ignore_index=True)
    policies = policies[policies.root_id.isin(root_ids)]
    contrasts = []
    paired_rows = []
    for method in ["GRPO-R6", "GRPO-R7", "SFT"]:
        learned = policies[policies.method_id == method].groupby("user_key")[["recall", "ndcg"]].mean()
        for control in ["Plan1-cos", "PlanK-study"]:
            baseline = frame[frame.method_id == control].set_index("user_key")[["recall", "ndcg"]]
            assert set(learned.index) == set(baseline.index)
            for metric in ["recall", "ndcg"]:
                differences = (learned[metric] - baseline[metric]).sort_index()
                delta = differences.to_numpy()
                rng = np.random.default_rng(2026)
                estimates = np.concatenate([
                    delta[rng.integers(len(delta), size=(1000, len(delta)))].mean(axis=1)
                    for _ in range(10)
                ])
                contrasts.append({"dataset": args.dataset, "protocol": "GTS", "method": method,
                                  "control": control, "metric": metric, "delta": float(delta.mean()),
                                  "ci_low": float(np.quantile(estimates, .025)),
                                  "ci_high": float(np.quantile(estimates, .975)),
                                  "users": len(delta), "policy_seeds": 3, "factor_seed": 17})
                paired_rows.extend({"method": method, "control": control, "metric": metric,
                                    "user_key": user, "difference": value}
                                   for user, value in differences.items())
    pd.DataFrame(contrasts).to_csv(out / "contrasts.csv", index=False)
    pd.DataFrame(paired_rows).to_csv(out / "paired_differences.csv", index=False)
    checks = {"test_evaluated": False, "full_cohort": args.max_roots is None,
              "roots": len(root_ids), "same_candidates_across_policy_seeds": True,
              "same_targets_across_policy_seeds": True, "all_static_rankings_identical": True,
              "baseline_evaluations_per_user": 1, "policy_seeds": [17, 41, 97]}
    write_json(out / "checks.json", checks)
    write_json(out / "status.json", {**status, "stage": "completed"})
    complete_manifest(out, {"config": vars(args), "code": code_hashes(), "environment": environment(),
                           "split_id": split.id, "factor_file_sha256": sha(config["factors"]),
                           "reference_manifests": {str(seed): sha(Path(args.batch) / f"grpo_{args.dataset}_GTS_{seed}/manifest.json")
                                                   for seed in [17, 41, 97]},
                           "search": {"depth": 3, "paths": 128, "width": 20, "gamma": .95,
                                      "eta": .1, "confidence": "C3", "readout": "root_topK"},
                           "wall_seconds": time.monotonic() - started,
                           "limitations": ["Validation only; fixed factors",
                                           "Tree uses iALS heuristic reward; GRPO uses logged LIST reward",
                                           "Deterministic tree evaluated once, not three independent fits",
                                           "No end-to-end latency or simulator-transfer claim"]})
    print(verify(out), flush=True)


if __name__ == "__main__":
    main()
