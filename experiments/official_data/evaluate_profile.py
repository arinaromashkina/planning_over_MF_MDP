"""Matched evaluation with validation-selected MF settings; derived from matched.py."""
from __future__ import annotations

import argparse
from dataclasses import asdict
import json
from pathlib import Path
import time
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "experiments/archive_comparison"))

import numpy as np
import scipy.sparse as sp

from common import (RestrictedArchiveIndex, archive_import, environment, finish_manifest,
                    paper_state, select_users, sha, source_hashes, write_json)
from mf_mdp.reproduction import Catalog, SearchConfig, search
from mf_mdp.study.metrics import ranking_metrics, stable_rank


class Prepared:
    def __init__(self, path: Path):
        self.path = path
        self.meta = json.loads((path / "metadata.json").read_text())
        self.manifest = json.loads((path / "manifest.json").read_text())
        for name, digest in self.manifest.items():
            if sha(path / name) != digest:
                raise ValueError(f"Changed prepared input: {name}")
        self.arrays = {name: np.load(path / f"{name}.npy", mmap_mode="r")
                       for name in ("history_items", "history_offsets", "valid_items", "valid_offsets",
                                    "test_items", "test_offsets", "valid_users", "test_users", "pool")}

    def items(self, user: int, stage: str) -> np.ndarray:
        offsets = self.arrays[f"{stage}_offsets"]
        return self.arrays[f"{stage}_items"][offsets[user]:offsets[user + 1]]

    def root(self, user: int, holdout: str) -> tuple[np.ndarray, set[int]]:
        history = self.items(user, "history")
        if holdout == "test":
            history = np.concatenate([history, self.items(user, "valid")])
        return history, set(int(i) for i in self.items(user, holdout))


class Recorder:
    def __init__(self, out: Path, stage: str):
        self.out, self.stage = out, stage
        self.handle = (out / f"{stage}_rankings.jsonl").open("w")
        self.rows: dict[str, list[dict]] = {}

    def emit(self, user, method, ranking, targets, elapsed, **diagnostic):
        result = ranking_metrics(ranking, targets)
        row = {"user": int(user), "method": method, "ranking": ranking, "targets": sorted(targets),
               **result, "latency_s": elapsed, **diagnostic}
        self.handle.write(json.dumps(row) + "\n")
        self.rows.setdefault(method, []).append({**result, "latency_s": elapsed})

    def means(self):
        return {name: {**{k: float(np.mean([row[k] for row in rows])) for k in ("recall", "ndcg", "latency_s")},
                       "n_users": len(rows)} for name, rows in self.rows.items()}

    def close(self):
        self.handle.close()
        means = self.means()
        write_json(self.out / f"{self.stage}_metrics.json", means)
        return means


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--archive", required=True)
    p.add_argument("--prepared", required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--users", type=int, default=150)
    p.add_argument("--valid-users", type=int, default=50)
    p.add_argument("--mf-config", type=Path, required=True)
    p.add_argument("--factor-file", type=Path)
    args = p.parse_args()
    mf = json.loads(args.mf_config.read_text())
    mf["seed"] = args.seed
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=False)
    start = time.monotonic()
    write_json(out / "status.json", {"stage": "checking_inputs"})
    original = archive_import(args.archive)
    data = Prepared(Path(args.prepared))
    valid_users = select_users(data.arrays["valid_users"], args.valid_users)
    test_users = select_users(data.arrays["test_users"], args.users)
    archive_cfg = original.planner.MCTSConfig(n_iterations=400, expand_l=40, horizon=10,
                                              gamma=.95, value="dot", align_weight=.1,
                                              c_uct=.3, readout="blend", blend_beta=.4)
    config = {"arguments": {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()}, "data": data.meta, "environment": environment(),
              "input_manifest_sha256": sha(Path(args.prepared) / "manifest.json"),
              "sources": source_hashes(), "archive_source_hashes": json.loads(
                  (Path(__file__).resolve().parents[2] / "research/archive_comparison/archive_source_hashes.json").read_text()),
              "mf": mf, "profile_runner_sha256": sha(__file__), "mf_config_sha256": sha(args.mf_config),
              "archive_mcts": asdict(archive_cfg), "paper_mcts": {"simulations": 400, "width": 40,
                    "horizon": 10, "gamma": .95, "c_uct_grid": [.3, 1.], "eta_grid": [.1, 1.]},
              "cohorts": {"valid": valid_users.tolist(), "test": test_users.tolist(), "fixed_across_factor_seeds": True},
              "protocol": "Same training factors, histories, pools, users and all-target metric denominator"}
    write_json(out / "config.json", config)
    train = sp.load_npz(Path(args.prepared) / "train.npz")
    write_json(out / "status.json", {"stage": "original_ials_training", "nnz": train.nnz})
    print(f"training {data.meta['dataset']} {data.meta['protocol']} seed{args.seed}, {train.shape}, nnz={train.nnz}", flush=True)
    if args.factor_file:
        V = np.load(args.factor_file)
        assert V.shape == (train.shape[1], mf["factors"])
        config["source_factor_sha256"] = sha(args.factor_file)
        write_json(out / "config.json", config)
    else:
        V = original.als.train_ials(train, **config["mf"]).item_factors
    del train
    np.save(out / "factors.npy", V)
    gram = V.T @ V
    catalog = Catalog(V)
    catalog.active = np.intersect1d(catalog.active, data.arrays["pool"])
    archive_index = RestrictedArchiveIndex(original.index.VectorIndex, V, data.arrays["pool"])
    archive_planner = original.planner.MCTSPlanner(V, archive_index, archive_cfg)
    print(f"training completed after {time.monotonic()-start:.1f}s; index={archive_index.backend}", flush=True)

    variants = [(timing, sim) for timing in ("pre", "post") for sim in ("dot", "cos")]
    valid = Recorder(out, "valid")
    cache = {}
    for user in valid_users:
        history, targets = data.root(int(user), "valid")
        state = paper_state(V, history, mf["alpha"], mf["reg"], gram)
        cache[int(user)] = state, targets
        ids = catalog.available(state)
        for timing, sim in variants:
            for eta in (.1, 1.):
                t0 = time.perf_counter()
                ranking = stable_rank(ids, catalog.values(state, ids, sim, eta, timing), 10)
                valid.emit(user, f"paper_plan1_{timing}_{sim}_eta{eta:g}", ranking, targets, time.perf_counter()-t0)
    scores = valid.means()
    eta_selection = {f"{timing}_{sim}": max((.1, 1.), key=lambda eta: scores[f"paper_plan1_{timing}_{sim}_eta{eta:g}"]["ndcg"])
                     for timing, sim in variants}
    for c_uct in (.3, 1.):
        cfg = SearchConfig(simulations=400, width=40, horizon=10, gamma=.95,
                           c_uct=c_uct, eta=eta_selection["pre_cos"])
        for j, user in enumerate(valid_users):
            state, targets = cache[int(user)]
            t0 = time.perf_counter()
            ranking, diagnostics = search(catalog, state, cfg)
            valid.emit(user, f"paper_mcts_cuct{c_uct:g}", ranking, targets, time.perf_counter()-t0,
                       tree=diagnostics)
            if (j + 1) % 10 == 0:
                write_json(out / "status.json", {"stage": "validation_tree", "c_uct": c_uct,
                                                "users_done": j + 1, "users_total": len(valid_users)})
    valid_metrics = valid.close()
    chosen_c = max((.3, 1.), key=lambda c: valid_metrics[f"paper_mcts_cuct{c:g}"]["ndcg"])
    selected = {"eta": eta_selection, "c_uct": chosen_c, "criterion": "validation mean user nDCG; ties first smaller value"}
    write_json(out / "selection.json", selected)
    del cache, valid

    test = Recorder(out, "test")
    cfg = SearchConfig(simulations=400, width=40, horizon=10, gamma=.95,
                       c_uct=chosen_c, eta=eta_selection["pre_cos"])
    pool_set = set(int(i) for i in data.arrays["pool"])
    for j, user in enumerate(test_users):
        history, targets = data.root(int(user), "test")
        used = set(int(i) for i in history)
        state = paper_state(V, history, mf["alpha"], mf["reg"], gram)
        archive_state = original.als.ALSState.from_history(V, history, reg=mf["reg"])
        ids = catalog.available(state)
        diagnostic = {"history_events": len(history), "history_items": len(used),
                      "targets_seen": len(targets & used), "targets_in_pool": len(targets & pool_set),
                      "reachable_recall_max": min(10, len(targets & pool_set - used)) / len(targets)}

        def emit(method, ranking, since, **extra):
            assert not set(ranking) & used, (method, "consumed recommendation")
            assert set(ranking) <= pool_set, (method, "outside candidate pool")
            test.emit(user, method, ranking, targets, time.perf_counter()-since, **diagnostic, **extra)

        t0 = time.perf_counter()
        emit("archive_static_dot", original.baseline.static_topk(archive_state, archive_index, 10, used), t0)
        t0 = time.perf_counter()
        emit("archive_greedy_dot", original.baseline.sequential_greedy(archive_state, archive_index, V, 10, used), t0)
        t0 = time.perf_counter()
        emit("archive_mcts_blend", archive_planner.plan(archive_state, used_items=used), t0)
        for sim in ("dot", "cos"):
            t0 = time.perf_counter()
            emit(f"paper_static_{sim}", stable_rank(ids, catalog.scores(state, ids, sim), 10), t0)
        for timing, sim in variants:
            t0 = time.perf_counter()
            ranking = stable_rank(ids, catalog.values(state, ids, sim, eta_selection[f"{timing}_{sim}"], timing), 10)
            emit(f"paper_plan1_{timing}_{sim}", ranking, t0)
        t0 = time.perf_counter()
        ranking, diagnostics = search(catalog, state, cfg)
        emit("paper_mcts", ranking, t0, tree=diagnostics)
        if (j + 1) % 10 == 0:
            write_json(out / "status.json", {"stage": "test", "users_done": j + 1, "users_total": len(test_users)})
            print(f"test {j+1}/{len(test_users)}, elapsed {time.monotonic()-start:.1f}s", flush=True)
    test.close()
    write_json(out / "status.json", {"stage": "completed", "elapsed_s": time.monotonic()-start})
    finish_manifest(out)
    print(f"completed {data.meta['dataset']}/{data.meta['protocol']}: {time.monotonic()-start:.1f}s", flush=True)


if __name__ == "__main__":
    main()
