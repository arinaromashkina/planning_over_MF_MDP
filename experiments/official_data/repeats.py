"""Allow previously consumed tracks, reusing frozen YAMBDA factors and cohorts."""
from __future__ import annotations

import argparse
from dataclasses import asdict
import json
from pathlib import Path
import sys
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "experiments/archive_comparison"))
from common import RestrictedArchiveIndex, archive_import, finish_manifest, paper_state, sha, write_json
from matched import Prepared, Recorder
from mf_mdp.mdp import MFState
from mf_mdp.reproduction import Catalog, SearchConfig, search
from mf_mdp.study.metrics import stable_rank


def repeat_state(V, history, gram):
    state = paper_state(V, history, 40., .1, gram)
    # History still defines P and u. Only the exclusion list for future actions changes.
    return MFState(state.P, state.u, ())


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--prepared", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    start = time.monotonic()
    old = json.loads((args.reference / "config.json").read_text())
    old_manifest = json.loads((args.reference / "manifest.json").read_text())
    assert sha(args.reference / "factors.npy") == old_manifest["factors.npy"]
    data = Prepared(args.prepared)
    assert sha(args.prepared / "manifest.json") == old["input_manifest_sha256"]
    assert old["data"]["dataset"] == "YAMBDA"
    V = np.load(args.reference / "factors.npy", mmap_mode="r")
    (args.output / "factors.npy").symlink_to((args.reference / "factors.npy").resolve())
    gram = V.T @ V
    original = archive_import(ROOT / "vendor_archive")
    archive_cfg = original.planner.MCTSConfig(**old["archive_mcts"])
    index = RestrictedArchiveIndex(original.index.VectorIndex, V, data.arrays["pool"])
    planner = original.planner.MCTSPlanner(V, index, archive_cfg)
    catalog = Catalog(V)
    catalog.active = np.intersect1d(catalog.active, data.arrays["pool"])
    config = {**old, "arguments": {"seed": old["mf"]["seed"], "reference": str(args.reference),
                                   "prepared": str(args.prepared), "output": str(args.output)},
              "repeat_policy": "allow history items; forbid duplicate recommendations within list",
              "factors_mode": "reuse original factors without retraining",
              "reference_manifest_sha256": sha(args.reference / "manifest.json"),
              "reference_config_sha256": sha(args.reference / "config.json"),
              "repeat_runner_sha256": sha(__file__)}
    write_json(args.output / "config.json", config)
    variants = [(timing, sim) for timing in ("pre", "post") for sim in ("dot", "cos")]
    valid = Recorder(args.output, "valid")
    cached = {}
    for user in old["cohorts"]["valid"]:
        history, targets = data.root(user, "valid")
        state = repeat_state(V, history, gram)
        cached[user] = state, targets
        ids = catalog.available(state)
        for timing, sim in variants:
            for eta in (.1, 1.):
                t = time.perf_counter()
                ranking = stable_rank(ids, catalog.values(state, ids, sim, eta, timing), 10)
                valid.emit(user, f"paper_plan1_{timing}_{sim}_eta{eta:g}", ranking, targets, time.perf_counter() - t)
    scores = valid.means()
    etas = {f"{timing}_{sim}": max((.1, 1.), key=lambda eta: scores[f"paper_plan1_{timing}_{sim}_eta{eta:g}"]["ndcg"])
            for timing, sim in variants}
    for c in (.3, 1.):
        cfg = SearchConfig(simulations=400, width=40, horizon=10, gamma=.95, c_uct=c, eta=etas["pre_cos"])
        for j, user in enumerate(old["cohorts"]["valid"]):
            state, targets = cached[user]
            t = time.perf_counter()
            ranking, diagnostics = search(catalog, state, cfg)
            valid.emit(user, f"paper_mcts_cuct{c:g}", ranking, targets, time.perf_counter()-t, tree=diagnostics)
            write_json(args.output / "status.json", {"stage": "validation", "c_uct": c, "users_done": j + 1})
    metrics = valid.close()
    chosen_c = max((.3, 1.), key=lambda c: metrics[f"paper_mcts_cuct{c:g}"]["ndcg"])
    write_json(args.output / "selection.json", {"eta": etas, "c_uct": chosen_c,
        "criterion": "validation mean user nDCG; ties first smaller value"})
    del cached, valid
    cfg = SearchConfig(simulations=400, width=40, horizon=10, gamma=.95, c_uct=chosen_c, eta=etas["pre_cos"])
    recorder = Recorder(args.output, "test")
    pool = set(int(i) for i in data.arrays["pool"])
    for j, user in enumerate(old["cohorts"]["test"]):
        history, targets = data.root(user, "test")
        seen = set(int(i) for i in history)
        state = repeat_state(V, history, gram)
        archive_state = original.als.ALSState.from_history(V, history, reg=.1)
        ids = catalog.available(state)
        diagnostic = {"history_events": len(history), "history_items": len(seen),
            "targets_seen": len(targets & seen), "targets_in_pool": len(targets & pool),
            "reachable_recall_max": min(10, len(targets & pool)) / len(targets)}

        def emit(method, ranking, since, **extra):
            assert len(ranking) == len(set(ranking)) and set(ranking) <= pool
            recorder.emit(user, method, ranking, targets, time.perf_counter()-since,
                          **diagnostic, recommended_seen=len(set(ranking) & seen), **extra)

        t = time.perf_counter()
        emit("archive_static_dot", original.baseline.static_topk(archive_state, index, 10, set()), t)
        t = time.perf_counter()
        emit("archive_greedy_dot", original.baseline.sequential_greedy(archive_state, index, V, 10, set()), t)
        t = time.perf_counter()
        emit("archive_mcts_blend", planner.plan(archive_state, used_items=set()), t)
        for sim in ("dot", "cos"):
            t = time.perf_counter()
            emit(f"paper_static_{sim}", stable_rank(ids, catalog.scores(state, ids, sim), 10), t)
        for timing, sim in variants:
            t = time.perf_counter()
            emit(f"paper_plan1_{timing}_{sim}", stable_rank(ids, catalog.values(state, ids, sim, etas[f"{timing}_{sim}"], timing), 10), t)
        t = time.perf_counter()
        ranking, diagnostics = search(catalog, state, cfg)
        emit("paper_mcts", ranking, t, tree=diagnostics)
        if (j + 1) % 10 == 0:
            write_json(args.output / "status.json", {"stage": "test", "users_done": j + 1, "users_total": len(old["cohorts"]["test"])})
    recorder.close()
    write_json(args.output / "status.json", {"stage": "completed", "elapsed_s": time.monotonic() - start})
    finish_manifest(args.output)


if __name__ == "__main__":
    main()
