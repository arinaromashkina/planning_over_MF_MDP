"""Select finite planner families on validation, then evaluate frozen choices."""
from __future__ import annotations

import argparse
from dataclasses import asdict
import json
from pathlib import Path
import sys
import time

import numpy as np
import scipy.sparse as sp

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "experiments/archive_comparison"))
from common import finish_manifest, paper_state, sha, write_json
from matched import Prepared, Recorder
from mf_mdp.reproduction import Catalog as LegacyCatalog, SearchConfig, search as legacy_search
from mf_mdp.study.metrics import stable_rank
from planners import Catalog, RewardConfig, greedy, beam_search, mcts
from train import data_path, users_for

BEAMS = ({"beam_width": 4, "width": 10, "gamma": .95},
         {"beam_width": 12, "width": 10, "gamma": .95},
         {"beam_width": 8, "width": 20, "gamma": .95},
         {"beam_width": 8, "width": 20, "gamma": .5})
TREES = ({"simulations": 128, "width": 10, "c_uct": .1},
         {"simulations": 256, "width": 10, "c_uct": .1},
         {"simulations": 256, "width": 20, "c_uct": .1},
         {"simulations": 256, "width": 20, "c_uct": .5})


def choose_mf(training: Path, dataset: str, protocol: str):
    options = []
    for profile in range(9 if dataset == "ML-1M" else 8):
        path = training / f"{dataset}_{protocol}_profile{profile}"
        assert json.loads((path / "status.json").read_text())["stage"] == "completed"
        manifest = json.loads((path / "manifest.json").read_text())
        for name in ("selection.json", "config.json", "best_factors.npy"):
            assert sha(path / name) == manifest[name]
        cfg = json.loads((path / "config.json").read_text())
        selected = json.loads((path / "selection.json").read_text())
        options.append({"path": str(path), "profile": profile, "mf": cfg["mf"], "epoch": selected["epoch"],
            "validation_ndcg": selected["metrics"]["static_dot"]["ndcg"],
            "factor_sha256": manifest["best_factors.npy"]})
    return max(options, key=lambda r: (r["validation_ndcg"], -r["profile"], -r["epoch"])), options


def run_method(method, catalog, state, popularity, legacy):
    family = method["family"]
    diagnostic = {}
    if family in ("static_dot", "static_cos"):
        ids, scores = catalog.scores(state, family.removeprefix("static_"))
        ranking = stable_rank(ids, scores, 10)
    elif family == "popularity":
        ids, _ = catalog.scores(state, "dot")
        ranking = stable_rank(ids, popularity[ids], 10)
    elif family == "legacy_mcts":
        ranking, diagnostic = legacy_search(legacy, state, SearchConfig(
            simulations=400, width=40, horizon=10, gamma=.95, c_uct=.3, eta=.1))
    else:
        cfg = RewardConfig(**method["reward"])
        settings = method.get("settings", {})
        if family == "plan1":
            ids, _ = catalog.scores(state, cfg.sim)
            ranking = stable_rank(ids, catalog.values(state, ids, cfg), 10)
        elif family == "greedy":
            ranking, value = greedy(catalog, state, cfg, **settings)
            diagnostic = {"objective": value}
        elif family == "beam":
            ranking, diagnostic = beam_search(catalog, state, cfg, **settings)
        elif family == "mcts":
            ranking, diagnostic = mcts(catalog, state, cfg, **settings)
        else:
            raise ValueError(family)
    assert len(set(ranking)) == len(ranking) and len(ranking) <= 10
    assert not set(ranking) & set(state.consumed)
    return ranking, diagnostic


def context(data, V, mf, users, stage):
    gram = V.T @ V
    cached = []
    for user in users:
        history, targets = data.root(int(user), stage)
        state = paper_state(V, history, mf["alpha"], mf["reg"], gram)
        cached.append((int(user), targets, state, Catalog(V, data.arrays["pool"], state)))
    return cached


def measure(out, stage, methods, cached, popularity, legacy, progress_label):
    recorder = Recorder(out, stage)
    for j, (user, targets, state, catalog) in enumerate(cached):
        cache = {}
        for method in methods:
            signature = json.dumps({k: v for k, v in method.items() if k != "name"}, sort_keys=True)
            if signature not in cache:
                start = time.perf_counter()
                ranking, diagnostic = run_method(method, catalog, state, popularity, legacy)
                cache[signature] = ranking, diagnostic, time.perf_counter() - start
            ranking, diagnostic, elapsed = cache[signature]
            assert set(ranking) <= set(catalog.pool)
            recorder.emit(user, method["name"], ranking, targets, elapsed, tree=diagnostic)
        if (j + 1) % 10 == 0:
            write_json(out.parent / "status.json", {"stage": progress_label, "users_done": j + 1, "users_total": len(cached)})
    return recorder.close()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", required=True, choices=("ML-1M", "KuaiRec"))
    parser.add_argument("--protocol", required=True, choices=("LLN", "GTS"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--training", type=Path, default=ROOT / "outputs/training_20261217")
    parser.add_argument("--selection", type=Path)
    parser.add_argument("--factor-file", type=Path)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    data = Prepared(data_path(args.dataset, args.protocol))
    if args.selection:
        selected = json.loads((args.selection / "selection.json").read_text())
        manifest = json.loads((args.selection / "manifest.json").read_text())
        assert sha(args.selection / "selection.json") == manifest["selection.json"]
        tuning_cfg = json.loads((args.selection / "config.json").read_text())
        for name in ("evaluate.py", "planners.py"):
            assert tuning_cfg["sources"][name] == sha(Path(__file__).with_name(name)), (name, "changed since validation")
        choice = selected["mf"]
        factor_file = args.factor_file or Path(choice["path"]) / "best_factors.npy"
        if args.seed != 0:
            fit_cfg = json.loads((factor_file.parent / "config.json").read_text())
            fit_manifest = json.loads((factor_file.parent / "manifest.json").read_text())
            assert sha(factor_file) == fit_manifest[factor_file.name]
            assert fit_cfg["dataset"] == args.dataset and fit_cfg["protocol"] == args.protocol
            assert fit_cfg["input_manifest_sha256"] == sha(data.path / "manifest.json")
            assert fit_cfg["mf"]["seed"] == args.seed and fit_cfg["mf"]["max_epochs"] == choice["epoch"]
            for name in ("factors", "alpha", "reg"):
                assert fit_cfg["mf"][name] == choice["mf"][name]
    else:
        choice, candidates = choose_mf(args.training, args.dataset, args.protocol)
        write_json(args.output / "mf_selection.json", {"selected": choice, "candidates": candidates})
        factor_file = Path(choice["path"]) / "best_factors.npy"
    V = np.load(factor_file).astype(np.float64)
    if args.seed == 0:
        assert sha(factor_file) == choice["factor_sha256"]
    users = users_for(data, "test" if args.selection else "valid", 200 if args.selection else 100)
    config = {"dataset": args.dataset, "protocol": args.protocol, "seed": args.seed, "mf": choice,
        "factor_file": str(factor_file), "factor_sha256": sha(factor_file), "users": users.tolist(),
        "input_manifest_sha256": sha(data.path / "manifest.json"),
        "stage": "test" if args.selection else "validation", "sources": {p.name: sha(p) for p in Path(__file__).parent.glob("*.py")}}
    if args.selection:
        config["selection_sha256"] = sha(args.selection / "selection.json")
    write_json(args.output / "config.json", config)
    cached = context(data, V, choice["mf"], users, "test" if args.selection else "valid")
    train = sp.load_npz(data.path / "train.npz")
    popularity = np.asarray(train.sum(0)).ravel()
    del train
    legacy = LegacyCatalog(V)
    legacy.active = np.intersect1d(legacy.active, data.arrays["pool"])
    if args.selection:
        methods = selected["methods"]
        directory = args.output / "test"
        directory.mkdir()
        measure(directory, "test", methods, cached, popularity, legacy, "test")
        finish_manifest(directory)
    else:
        methods = [{"name": family, "family": family} for family in ("popularity", "static_dot", "static_cos", "legacy_mcts")]
        rewards = [asdict(RewardConfig(sim, mode, choice["mf"]["alpha"], eta, "pre"))
                   for sim in ("dot", "cos") for mode in ("unit", "matched") for eta in (0., .1, 1.)]
        for j, reward in enumerate(rewards):
            methods.append({"name": f"greedy{j}", "family": "greedy", "reward": reward})
            for timing in ("pre", "post"):
                methods.append({"name": f"plan1_{j}_{timing}", "family": "plan1", "reward": {**reward, "timing": timing}})
        write_json(args.output / "registered_grid.json", {"stage1": methods, "beams": BEAMS, "trees": TREES,
            "rule": "take top2 pre-reward settings by sequential-greedy validation nDCG; tune each tree family; ties fixed enumeration"})
        directory = args.output / "screen"
        directory.mkdir()
        scores = measure(directory, "valid", methods, cached, popularity, legacy, "screen")
        finish_manifest(directory)
        top = sorted(range(len(rewards)), key=lambda j: (-scores[f"greedy{j}"]["ndcg"], j))[:2]
        trees = []
        for j in top:
            for family, grid in (("beam", BEAMS), ("mcts", TREES)):
                for k, settings in enumerate(grid):
                    trees.append({"name": f"{family}_{j}_{k}", "family": family, "reward": rewards[j], "settings": settings})
        write_json(args.output / "tree_grid.json", trees)
        directory = args.output / "tree"
        directory.mkdir()
        scores.update(measure(directory, "valid", trees, cached, popularity, legacy, "tree_selection"))
        finish_manifest(directory)
        all_methods = methods + trees

        def winner(families):
            candidates = [m for m in all_methods if m["family"] in families]
            return max(candidates, key=lambda m: scores[m["name"]]["ndcg"])

        chosen = [m for m in methods if m["family"] in ("popularity", "static_dot", "static_cos", "legacy_mcts")]
        chosen += [{**winner((family,)), "name": family} for family in ("plan1", "greedy", "beam", "mcts")]
        tree_winner = winner(("beam", "mcts"))
        chosen.append({**tree_winner, "name": "selected_tree"})
        chosen.append({"name": "greedy_tree_reward", "family": "greedy", "reward": tree_winner["reward"],
            "settings": {"width": tree_winner["settings"]["width"], "gamma": tree_winner["settings"].get("gamma", .95)}})
        selected = {"mf": choice, "methods": chosen, "validation_scores": scores,
            "selected_tree_name": tree_winner["name"], "best_static_name": winner(("static_dot", "static_cos", "popularity"))["name"],
            "top_reward_indices": top, "criterion": "validation mean user nDCG; no test evaluation"}
        write_json(args.output / "selection.json", selected)
    write_json(args.output / "status.json", {"stage": "completed"})
    finish_manifest(args.output)


if __name__ == "__main__":
    main()
