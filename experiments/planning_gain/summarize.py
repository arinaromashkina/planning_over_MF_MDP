"""Independent metric verification, learning curves and paired planning comparisons."""
from __future__ import annotations

import argparse
from collections import defaultdict
import csv
import json
import math
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "experiments/archive_comparison"))
from common import sha, write_json
from summarize import write_csv


def read(path):
    return json.loads(path.read_text())


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--input", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--partial", action="store_true")
    args = p.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    proof = {"partial": args.partial, "hashes": 0, "ranking_rows": 0, "runtime_source_records": 0}

    def verify(path, runtime=()):
        assert read(path / "status.json")["stage"] == "completed", path
        for manifest_path in [path / "manifest.json", *path.glob("*/manifest.json")]:
            manifest = read(manifest_path)
            for name, digest in manifest.items():
                target = manifest_path.parent / name
                if target.exists():
                    assert sha(target) == digest, target
                    proof["hashes"] += 1
                else:
                    assert name.endswith(".npy"), target
        cfg = read(path / "config.json")
        for name in runtime:
            assert cfg["sources"][name] == sha(Path(__file__).with_name(name)), (path, name)
            proof["runtime_source_records"] += 1
        rankings = {}
        for filename in list(path.glob("*_rankings.jsonl")) + list(path.glob("*/*_rankings.jsonl")):
            stage = filename.name.removesuffix("_rankings.jsonl")
            rows = [json.loads(line) for line in filename.read_text().splitlines()]
            groups, unique, cohort = defaultdict(list), set(), None
            for row in rows:
                key = row["method"], row["user"]
                assert key not in unique
                unique.add(key)
                rec, target = row["ranking"], set(row["targets"])
                assert target and len(rec) <= 10 and len(rec) == len(set(rec))
                recall = len(set(rec) & target) / len(target)
                dcg = sum(1 / math.log2(j + 2) for j, i in enumerate(rec) if i in target)
                ideal = sum(1 / math.log2(j + 2) for j in range(min(10, len(target))))
                assert abs(row["recall"] - recall) < 1e-12
                assert abs(row["ndcg"] - dcg / ideal) < 1e-12
                groups[row["method"]].append(row)
            metrics = read(filename.parent / f"{stage}_metrics.json")
            for method, group in groups.items():
                current = {r["user"]: r["targets"] for r in group}
                if cohort is None: cohort = current
                assert current == cohort
                expected_users = cfg.get("users", cfg.get("validation_users"))
                if expected_users is not None: assert set(current) == set(expected_users)
                assert len(group) == metrics[method]["n_users"]
                for metric in ("recall", "ndcg"):
                    assert abs(np.mean([r[metric] for r in group]) - metrics[method][metric]) < 1e-12
            proof["ranking_rows"] += len(rows)
            rankings[str(filename.relative_to(path))] = rows
        return cfg, rankings

    curves, profiles, learning = [], [], []
    training = args.input / "training_20261217"
    exits = sorted(training.glob("*.exit.json"))
    if not args.partial:
        assert len(exits) == 40 and (training / "exit_code").read_text().strip() == "0"
    for exit_path in exits:
        record = read(exit_path)
        assert record["exit_code"] == 0, record
        path = training / record["job"]
        cfg, _ = verify(path, ("train.py", "backend.py"))
        curve = read(path / "curve.json")
        assert [r["epoch"] for r in curve] == [1, 5, 10, 20, 40, 80]
        best = max(curve, key=lambda r: r["metrics"]["static_dot"]["ndcg"])
        assert read(path / "selection.json") == best
        profiles.append({"dataset": cfg["dataset"], "protocol": cfg["protocol"], "profile": cfg["profile"],
            **cfg["mf"], "selected_epoch": best["epoch"], "validation_ndcg": best["metrics"]["static_dot"]["ndcg"]})
        loss = [json.loads(line) for line in (path / "training.jsonl").read_text().splitlines()]
        assert len(loss) == 80 and all(np.isfinite(r["loss"]) for r in loss)
        for r in curve:
            assert r["metrics"] == read(path / f"epoch{r['epoch']}" / "valid_metrics.json")
            for method, metric in r["metrics"].items():
                curves.append({"dataset": cfg["dataset"], "protocol": cfg["protocol"], "profile": cfg["profile"],
                    "epoch": r["epoch"], "method": method, "loss": r["loss"], **metric})
        if cfg["profile"] == 0:
            first = next(r for r in curve if r["epoch"] == 10)
            last = curve[-1]
            learning.append({"dataset": cfg["dataset"], "protocol": cfg["protocol"],
                "loss10": first["loss"], "loss80": last["loss"],
                "recall10": first["metrics"]["static_dot"]["recall"], "recall80": last["metrics"]["static_dot"]["recall"],
                "ndcg10": first["metrics"]["static_dot"]["ndcg"], "ndcg80": last["metrics"]["static_dot"]["ndcg"],
                "best_epoch": best["epoch"]})

    planning, reference = args.input / "planning_20261217", args.input / "reference_20261217"
    if not args.partial:
        assert (planning / "exit_code").read_text().strip() == "0"
        assert (reference / "exit_code").read_text().strip() == "0"
        assert len(list(planning.glob("*.exit.json"))) == 24
        for path in planning.glob("*.exit.json"):
            assert read(path)["exit_code"] == 0, path
    selections, test_rows, per_seed, diagnostics = {}, {}, [], []
    for path in sorted(planning.glob("*_selection")):
        if not (path / "manifest.json").exists(): continue
        cfg, _ = verify(path, ("evaluate.py", "planners.py"))
        selected = read(path / "selection.json")
        choices = read(path / "mf_selection.json")
        expected = max(choices["candidates"], key=lambda r: (r["validation_ndcg"], -r["profile"], -r["epoch"]))
        assert choices["selected"] == selected["mf"] == expected
        methods = read(path / "registered_grid.json")["stage1"] + read(path / "tree_grid.json")
        scores = selected["validation_scores"]
        measured = read(path / "screen/valid_metrics.json") | read(path / "tree/valid_metrics.json")
        assert scores == measured
        tree_choice = max((m for m in methods if m["family"] in ("beam", "mcts")), key=lambda m: scores[m["name"]]["ndcg"])
        static_choice = max((m for m in methods if m["family"] in ("popularity", "static_dot", "static_cos")), key=lambda m: scores[m["name"]]["ndcg"])
        assert tree_choice["name"] == selected["selected_tree_name"]
        assert static_choice["name"] == selected["best_static_name"]
        for family in ("plan1", "greedy", "beam", "mcts"):
            winner = max((m for m in methods if m["family"] == family), key=lambda m: scores[m["name"]]["ndcg"])
            actual = next(m for m in selected["methods"] if m["name"] == family)
            assert actual == {**winner, "name": family}
        selections[cfg["dataset"], cfg["protocol"]] = selected
    for path in sorted(planning.glob("*_fit_seed*")):
        if (path / "manifest.json").exists(): verify(path, ("train.py", "backend.py"))
    for parent in (planning, reference):
        for path in sorted(parent.glob("*_test_seed*")):
            if not (path / "manifest.json").exists(): continue
            cfg, rankings = verify(path, ("evaluate.py", "planners.py") if parent == planning else ())
            rows = rankings["test/test_rankings.jsonl" if parent == planning else "test_rankings.jsonl"]
            key = cfg["dataset"], cfg["protocol"], cfg["seed"]
            if parent == reference:
                assert cfg["paired_test_config_sha256"] == sha(planning / path.name / "config.json")
                assert cfg["runner_sha256"] == sha(Path(__file__).with_name("reference.py"))
            test_rows.setdefault(key, []).extend(rows)
            groups = defaultdict(list)
            for row in rows: groups[row["method"]].append(row)
            for method, group in groups.items():
                per_seed.append({"dataset": key[0], "protocol": key[1], "seed": key[2], "method": method,
                    "n_users": len(group), **{m: float(np.mean([r[m] for r in group])) for m in ("recall", "ndcg", "latency_s")}})
    if not args.partial:
        assert len(selections) == 4 and len(test_rows) == 12
        assert len(per_seed) == 12 * 12
    cohorts = {}
    for (dataset, protocol, seed), rows in test_rows.items():
        groups = defaultdict(dict)
        for row in rows:
            assert row["user"] not in groups[row["method"]]
            groups[row["method"]][row["user"]] = row
        for method, group in groups.items():
            cohort = {u: r["targets"] for u, r in group.items()}
            key = dataset, protocol
            if key not in cohorts: cohorts[key] = cohort
            assert cohort == cohorts[key], (key, seed, method)
        if "selected_tree" not in groups: continue
        choice = selections[dataset, protocol]
        family = next(m["family"] for m in choice["methods"] if m["name"] == "selected_tree")
        for u, row in groups["selected_tree"].items():
            assert row["ranking"] == groups[family][u]["ranking"]
        for baseline in ("static_dot", "static_cos", "greedy_tree_reward"):
            pairs = [(r, groups[baseline][u]) for u, r in groups["selected_tree"].items()]
            diagnostics.append({"dataset": dataset, "protocol": protocol, "seed": seed,
                "baseline": baseline, "same_order_fraction": np.mean([a["ranking"] == b["ranking"] for a, b in pairs]),
                "same_set_fraction": np.mean([set(a["ranking"]) == set(b["ranking"]) for a, b in pairs]),
                "searched_length": np.mean([a["tree"]["searched_length"] for a, _ in pairs]),
                "tail_length": np.mean([a["tree"]["tail_length"] for a, _ in pairs])})
    grouped = defaultdict(list)
    for r in per_seed: grouped[r["dataset"], r["protocol"], r["method"]].append(r)
    aggregate = []
    for key, group in grouped.items():
        if not args.partial: assert sorted(r["seed"] for r in group) == [0, 1, 2]
        aggregate.append({"dataset": key[0], "protocol": key[1], "method": key[2], "n_seeds": len(group),
            "n_users": group[0]["n_users"], **{field: value for metric in ("recall", "ndcg", "latency_s")
            for field, value in ((metric, float(np.mean([r[metric] for r in group]))),
                                 (metric + "_sd", float(np.std([r[metric] for r in group], ddof=1)) if len(group) > 1 else None))}})
    paired = []
    for key, choice in selections.items():
        if not all((*key, seed) in test_rows for seed in range(3)): continue
        comparisons = [("selected_tree", choice["best_static_name"]), ("selected_tree", "static_dot"),
            ("selected_tree", "static_cos"), ("selected_tree", "greedy_tree_reward"),
            ("selected_tree", "greedy"), ("plan1", choice["best_static_name"]), ("static_dot", "old_static_dot")]
        for a, b in dict.fromkeys(comparisons):
            arrays = []
            for seed in range(3):
                rows = test_rows[*key, seed]
                first = {r["user"]: r for r in rows if r["method"] == a}
                second = {r["user"]: r for r in rows if r["method"] == b}
                if not second: break
                assert set(first) == set(second)
                users = sorted(first)
                assert all(first[u]["targets"] == second[u]["targets"] for u in users)
                arrays.append([[first[u][m] - second[u][m] for m in ("recall", "ndcg")] for u in users])
            if len(arrays) != 3: continue
            delta = np.mean(arrays, axis=0)
            boot = np.random.default_rng(20261217).integers(len(users), size=(10000, len(users)))
            distribution = delta[boot].mean(axis=1)
            for j, metric in enumerate(("recall", "ndcg")):
                lo, hi = np.quantile(distribution[:, j], [.025, .975])
                paired.append({"dataset": key[0], "protocol": key[1], "method": a, "baseline": b,
                    "metric": metric, "difference": float(delta[:, j].mean()), "ci95_low": float(lo), "ci95_high": float(hi),
                    "unit": "mean seeds per user, paired user bootstrap10000; exploratory"})
    for name, rows in (("curves.csv", curves), ("profiles.csv", profiles), ("iteration_effect.csv", learning),
                       ("per_seed.csv", per_seed), ("aggregate.csv", aggregate), ("paired.csv", paired),
                       ("tree_diagnostics.csv", diagnostics)):
        write_csv(args.output / name, rows)
    write_json(args.output / "selections.json", {"/".join(k): v for k, v in selections.items()})
    proof.update(training_jobs=len(exits), planner_selections=len(selections), test_jobs=len(test_rows),
                 summarizer_sha256=sha(__file__))
    write_json(args.output / "verification.json", proof)
    print(json.dumps(proof, indent=2))


if __name__ == "__main__":
    main()
