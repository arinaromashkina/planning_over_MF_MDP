"""Recompute saved retrieval metrics, selections and paired-user comparisons."""
import argparse
from collections import defaultdict
import csv
import hashlib
import json
import math
from pathlib import Path
import sys
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "experiments/archive_comparison"))
from common import sha, write_json

CONDITIONS = tuple(d + "_" + p for d in ("YAMBDA", "VK_UP", "VK_IP") for p in ("LLN", "GTS"))
STATIC = ("popularity", "static_dot", "static_cos", "item_norm", "leverage_only",
          "pool_norm", "pool_popularity", "pool_cosine")


def read(path):
    return json.loads(path.read_text())


def write_csv(path, rows):
    if not rows:
        return
    with path.open("w") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--partial", action="store_true")
    args = parser.parse_args()
    out = args.output
    out.mkdir(parents=True, exist_ok=True)
    proof = dict(partial=args.partial, hashes=0, source_records=0, ranking_rows=0, jobs={}, auxiliary_source_revisions={})
    samples, choices, cohorts = {}, {}, {}
    per_seed, curves, diagnostics, coverage, mf_choices = [], [], [], [], []

    def verify(path, fitting):
        assert read(path / "status.json")["stage"] == "completed", path
        cfg = read(path / "config.json")
        required = ('train.py','backend.py') if fitting else (
            'experiments/remaining_benchmarks/shared.py','experiments/remaining_benchmarks/run.py',
            'experiments/planning_followup/kernel.py','experiments/planning_gain/train.py',
            'experiments/planning_gain/backend.py','experiments/archive_comparison/common.py',
            'experiments/archive_comparison/matched.py','src/mf_mdp/mdp.py','src/mf_mdp/study/metrics.py')
        assert set(required) <= set(cfg['sources'])
        for name, digest in cfg["sources"].items():
            source = ROOT / ("experiments/planning_gain/" + name if fitting else name)
            auxiliary = (not fitting and name.startswith('experiments/remaining_benchmarks/')
                         and Path(name).name not in ('shared.py','run.py'))
            auxiliary |= fitting and name in ('audit.py','summarize.py','reference.py')
            if auxiliary and source.exists() and sha(source) != digest:
                proof['auxiliary_source_revisions'].setdefault(str(source.relative_to(ROOT)), {})[digest] = sha(source)
                continue
            assert source.exists() and sha(source) == digest, source
            proof["source_records"] += 1
        for manifest in (path / "manifest.json", *path.glob("*/manifest.json")):
            for name, digest in read(manifest).items():
                target = manifest.parent / name
                if target.exists():
                    assert sha(target) == digest, target
                    proof["hashes"] += 1
                else:
                    assert name.endswith(".npy"), target
        return cfg

    def rankings(path, cfg, stage, users):
        groups, targets_by_user, unique = defaultdict(list), {}, set()
        scores = read(path / (stage + "_metrics.json"))
        with (path / (stage + "_rankings.jsonl")).open() as handle:
            for line in handle:
                row = json.loads(line)
                key = row["method"], row["user"]
                assert key not in unique
                unique.add(key)
                ranking, targets = row["ranking"], set(row["targets"])
                assert targets and len(ranking) == len(set(ranking)) and len(ranking) <= 10
                recall = len(set(ranking) & targets) / len(targets)
                dcg = sum(1 / math.log2(j + 2) for j, i in enumerate(ranking) if i in targets)
                ideal = sum(1 / math.log2(j + 2) for j in range(min(10, len(targets))))
                assert abs(row["recall"] - recall) < 1e-12
                assert abs(row["ndcg"] - dcg / ideal) < 1e-12
                if row.get("search_pool") is not None:
                    assert set(ranking) <= set(row["search_pool"])
                digest = hashlib.sha256(json.dumps(sorted(targets)).encode()).hexdigest()
                assert targets_by_user.setdefault(row["user"], digest) == digest
                row.pop("targets")
                row.pop("search_pool", None)
                groups[row["method"]].append(row)
                proof["ranking_rows"] += 1
        assert set(groups) == set(scores)
        for method, rows in groups.items():
            assert sorted(r["user"] for r in rows) == sorted(users)
            assert len(rows) == scores[method]["n_users"]
            for metric in ("recall", "ndcg", "latency_s"):
                assert abs(np.mean([r[metric] for r in rows]) - scores[method][metric]) < 1e-12
        return groups, targets_by_user

    training = args.input / "training"
    evaluation = args.input / "evaluation"
    for folder, expected in ((training, 30), (evaluation, 24)):
        exits = list(folder.glob("*.exit.json"))
        proof["jobs"][folder.name] = len(exits)
        if not args.partial:
            assert len(exits) == expected
            assert (folder / "exit_code").read_text().strip() == "0"
        for path in exits:
            assert read(path)["exit_code"] == 0, path
    training_choices = {}
    for condition in CONDITIONS:
        selection_path = training / (condition + "_selection.json")
        if not selection_path.exists():
            assert args.partial
            continue
        selection = read(selection_path)
        assert len(selection["candidates"]) == 4
        assert selection["selected"] == max(
            selection["candidates"], key=lambda r: (r["validation_ndcg"], -r["profile"], -r["epoch"]))
        training_choices[condition] = selection
        for candidate in selection["candidates"]:
            folder = args.input / "reused" if candidate["reused"] else training
            path = folder / Path(candidate["path"]).name
            cfg = verify(path, True)
            curve = read(path / "curve.json")
            best = max(curve, key=lambda r: r["metrics"]["static_dot"]["ndcg"])
            assert best == read(path / "selection.json")
            assert candidate["epoch"] == best["epoch"]
            assert candidate["validation_ndcg"] == best["metrics"]["static_dot"]["ndcg"]
            assert candidate["factor_sha256"] == read(path / "manifest.json")["best_factors.npy"]
            assert cfg["mf"] == candidate["mf"]
            for row in curve:
                checkpoint = path / ("epoch" + str(row["epoch"]))
                rankings(checkpoint, cfg, "valid", cfg["validation_users"])
                assert row["metrics"] == read(checkpoint / "valid_metrics.json")
                curves.append(dict(condition=condition, profile=candidate["profile"], epoch=row["epoch"],
                                   loss=row["loss"], validation_ndcg=row["metrics"]["static_dot"]["ndcg"],
                                   reused=candidate["reused"]))
        chosen = selection["selected"]
        mf_choices.append(dict(condition=condition, profile=chosen["profile"], epoch=chosen["epoch"],
                               factors=chosen["mf"]["factors"], alpha=chosen["mf"]["alpha"],
                               reg=chosen["mf"]["reg"], validation_ndcg=chosen["validation_ndcg"],
                               reused=chosen["reused"]))
        for seed in (1, 2):
            path = training / f"{condition}_fit_seed{seed}"
            if not (path / "manifest.json").exists():
                assert args.partial
                continue
            cfg = verify(path, True)
            assert cfg["fit_only"] and cfg["mf"]["seed"] == seed
            assert cfg["mf"]["max_epochs"] == chosen["epoch"]
            assert read(path / "selection.json")["epoch"] == chosen["epoch"]
            for key in ("factors", "alpha", "reg"):
                assert cfg["mf"][key] == chosen["mf"][key]
        valid = evaluation / (condition + "_valid_seed0")
        if not (valid / "manifest.json").exists():
            assert args.partial
            continue
        cfg = verify(valid, False)
        choice = read(valid / "selection.json")
        scores = read(valid / "valid_metrics.json")
        grid = read(valid / "registered_grid.json")
        groups, _ = rankings(valid, cfg, "valid", cfg["users"])
        chosen_fit = (args.input / "reused" if chosen["reused"] else training) / Path(chosen["path"]).name
        fit_cfg = read(chosen_fit / "config.json")
        assert cfg["users"] == fit_cfg["validation_users"]
        fit_scores = read(chosen_fit / f"epoch{chosen['epoch']}" / "valid_metrics.json")
        for method in ("static_dot", "static_cos", "popularity"):
            for metric in ("recall", "ndcg"):
                assert abs(scores[method][metric] - fit_scores[method][metric]) < 1e-12
        assert choice["validation_scores"] == scores
        assert choice["best_static"] == max(STATIC, key=lambda m: scores[m]["ndcg"])
        winner = max((m for m in grid if m["family"] in ("beam", "mcts")),
                     key=lambda m: scores[m["name"]]["ndcg"])
        assert choice["selected_tree_name"] == winner["name"]
        for family in ("beam", "mcts"):
            best = max((m for m in grid if m["family"] == family), key=lambda m: scores[m["name"]]["ndcg"])
            actual = next(m for m in choice["methods"] if m["name"] == family)
            assert actual == {**best, "name": family}
        assert next(m for m in choice["methods"] if m["name"] == "selected_tree") == {**winner, "name": "selected_tree"}
        choices[condition] = choice
        for seed in range(3):
            path = evaluation / f"{condition}_test_seed{seed}"
            if not (path / "manifest.json").exists():
                assert args.partial
                continue
            cfg = verify(path, False)
            assert cfg["selection_sha256"] == sha(valid / "selection.json")
            assert read(path / "registered_grid.json") == choice["methods"]
            assert cfg["mf"] == chosen and cfg["seed"] == seed
            groups, targets = rankings(path, cfg, "test", cfg["users"])
            assert cohorts.setdefault(condition, targets) == targets
            assert len(groups) == 15 and len(targets) == 2000
            tree = {r["user"]: r for r in groups["selected_tree"]}
            family = next(m["family"] for m in choice["methods"] if m["name"] == "selected_tree")
            for row in groups[family]:
                assert row["ranking"] == tree[row["user"]]["ranking"]
            greedy_rows = {r["user"]: r for r in groups["greedy"]}
            for row in groups["greedy_tree_width"]:
                assert row["ranking"] == greedy_rows[row["user"]]["ranking"]
            for method, rows in groups.items():
                per_seed.append(dict(condition=condition, seed=seed, method=method, n_users=len(rows),
                    **{metric:float(np.mean([r[metric] for r in rows])) for metric in ("recall", "ndcg", "latency_s")}))
            for base in ("plan1_matched", "greedy", choice["best_static"]):
                pairs = [(tree[r["user"]], r) for r in groups[base]]
                diagnostics.append(dict(condition=condition, seed=seed, baseline=base,
                    same_set_fraction=float(np.mean([set(a["ranking"]) == set(b["ranking"]) for a,b in pairs])),
                    same_order_fraction=float(np.mean([a["ranking"] == b["ranking"] for a,b in pairs])),
                    searched_length=float(np.mean([a["tree"]["searched_length"] for a,b in pairs])),
                    tail_length=float(np.mean([a["tree"]["tail_length"] for a,b in pairs]))))
            coverage.append(dict(condition=condition, seed=seed, **read(path / "coverage.json")))
            samples[condition, seed] = {
                method: np.array([[r["recall"], r["ndcg"]] for r in sorted(rows, key=lambda r:r["user"])])
                for method, rows in groups.items()}
    if not args.partial:
        assert len(samples) == 18 and len(choices) == 6 and len(per_seed) == 270
        assert len(curves) == 144 and proof["ranking_rows"] == 1074000
    aggregate, grouped = [], defaultdict(list)
    for row in per_seed:
        grouped[row["condition"], row["method"]].append(row)
    for (condition, method), rows in grouped.items():
        if not args.partial:
            assert sorted(r["seed"] for r in rows) == [0, 1, 2]
        aggregate.append(dict(condition=condition, method=method, n_users=rows[0]["n_users"], n_seeds=len(rows),
            **{name:value for metric in ("recall", "ndcg", "latency_s") for name,value in (
                (metric, float(np.mean([r[metric] for r in rows]))),
                (metric + "_sd", float(np.std([r[metric] for r in rows], ddof=1)) if len(rows)>1 else None))}))
    paired = []
    for condition, choice in choices.items():
        if not all((condition, seed) in samples for seed in range(3)):
            continue
        comparisons = [("selected_tree", m) for m in
                       ("greedy", "plan1_matched", choice["best_static"], "static_dot", "pool_norm", "pool_popularity", "pool_cosine")]
        comparisons += [("plan1_matched", m) for m in ("static_dot", choice["best_static"])]
        for first, second in dict.fromkeys(comparisons):
            delta = np.mean([samples[condition,s][first] - samples[condition,s][second] for s in range(3)], axis=0)
            rng = np.random.default_rng(20261219)
            boot = [delta[rng.integers(len(delta), size=(250, len(delta)))].mean(axis=1) for _ in range(40)]
            interval = np.quantile(np.concatenate(boot), [.025, .975], axis=0)
            for j, metric in enumerate(("recall", "ndcg")):
                paired.append(dict(condition=condition, method=first, baseline=second, metric=metric,
                    difference=float(delta[:,j].mean()), ci95_low=float(interval[0,j]), ci95_high=float(interval[1,j]),
                    unit="seed-averaged users; paired bootstrap10000; exploratory"))
    for name, rows in (("aggregate", aggregate), ("per_seed", per_seed), ("paired", paired), ("curves", curves),
                       ("tree_diagnostics", diagnostics), ("coverage", coverage), ("mf_choices", mf_choices)):
        write_csv(out / (name + ".csv"), rows)
    write_json(out / "selections.json", choices)
    proof.update(test_jobs=len(samples), summarizer_sha256=sha(__file__))
    write_json(out / "verification.json", proof)
    print(json.dumps(proof, indent=2))


if __name__ == "__main__":
    main()
