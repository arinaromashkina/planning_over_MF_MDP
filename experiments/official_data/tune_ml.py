"""Predeclared ML-1M MF grid; select by validation Static-dot nDCG only."""
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from itertools import product
import json
import os
from pathlib import Path
import subprocess
import sys
import time

import numpy as np
import scipy.sparse as sp

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "experiments/archive_comparison"))
from common import archive_import, finish_manifest, paper_state, select_users, sha, write_json
from matched import Prepared, Recorder
from mf_mdp.reproduction import Catalog
from mf_mdp.study.metrics import stable_rank
from verify import verify

BASE = Path("/root/work/mf-mdp-archive-v-paper")
GRID = list(product((64, 128), (10., 40.), (.1, 1.)))


def trial(protocol, trial_id, output):
    settings = GRID[trial_id]
    mf = {"factors": settings[0], "alpha": settings[1], "reg": settings[2], "iterations": 20, "seed": 0}
    data = Prepared(BASE / f"data/common_v1/ML-1M_{protocol}")
    original = archive_import(ROOT / "vendor_archive")
    output.mkdir(parents=True, exist_ok=False)
    users = select_users(data.arrays["valid_users"], 1000)
    write_json(output / "config.json", {"protocol": protocol, "mf": mf, "valid_users": users.tolist(),
        "input_manifest_sha256": sha(data.path / "manifest.json"), "runner_sha256": sha(__file__),
        "criterion": "validation Static-dot nDCG only; fixed grid and seed0; no test evaluation"})
    V = original.als.train_ials(sp.load_npz(data.path / "train.npz"), **mf).item_factors
    np.save(output / "factors.npy", V)
    gram = V.T @ V
    catalog = Catalog(V)
    catalog.active = np.intersect1d(catalog.active, data.arrays["pool"])
    recorder = Recorder(output, "valid")
    for user in users:
        history, targets = data.root(int(user), "valid")
        state = paper_state(V, history, mf["alpha"], mf["reg"], gram)
        items = catalog.available(state)
        t = time.perf_counter()
        ranking = stable_rank(items, catalog.scores(state, items, "dot"), 10)
        recorder.emit(user, "paper_static_dot", ranking, targets, time.perf_counter() - t)
    recorder.close()
    write_json(output / "status.json", {"stage": "completed"})
    finish_manifest(output)
    verify(output)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--trial", type=int)
    parser.add_argument("--protocol", choices=["LLN", "GTS"])
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.trial is not None:
        trial(args.protocol, args.trial, args.output)
        return
    output = ROOT / "outputs/ml_validation_grid_20261216"
    output.mkdir(parents=True, exist_ok=False)
    write_json(output / "registered_grid.json", {"grid": GRID, "iterations": 20, "selection_seed": 0,
        "validation_users_max": 1000, "criterion": "Static-dot validation nDCG; ties lower trial id",
        "runner_sha256": sha(__file__), "test_tuning": False})
    environment = os.environ.copy()
    environment.update(OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", PYTHONPATH=str(ROOT / "src"))

    def run_trial(job):
        protocol, trial_id = job
        name = f"ML-1M_{protocol}_trial{trial_id}"
        command = [sys.executable, __file__, "--trial", str(trial_id), "--protocol", protocol, "--output", str(output / name)]
        with (output / f"{name}.log").open("w") as log:
            code = subprocess.call(command, stdout=log, stderr=subprocess.STDOUT, env=environment)
        write_json(output / f"{name}.exit.json", {"job": name, "exit_code": code})
        print("TRIAL", name, code, flush=True)
        if code:
            raise RuntimeError(name)
        return name

    with ThreadPoolExecutor(max_workers=2) as pool:
        for future in as_completed([pool.submit(run_trial, (protocol, trial_id))
                                   for protocol in ("LLN", "GTS") for trial_id in range(len(GRID))]):
            future.result()
    selected = {}
    for protocol in ("LLN", "GTS"):
        metrics = [json.loads((output / f"ML-1M_{protocol}_trial{j}/valid_metrics.json").read_text())["paper_static_dot"]["ndcg"] for j in range(len(GRID))]
        chosen = int(np.argmax(metrics))
        reference = output / f"ML-1M_{protocol}_trial{chosen}"
        config = json.loads((reference / "config.json").read_text())
        write_json(output / f"{protocol}_selected_mf.json", config["mf"])
        selected[protocol] = {"trial": chosen, "mf": config["mf"], "validation_ndcg": metrics[chosen],
                              "all_validation_scores": metrics}
    write_json(output / "selection.json", selected)
    evaluation = ROOT / "outputs/ml_selected_20261216"
    evaluation.mkdir(parents=True, exist_ok=False)

    def evaluate(job):
        protocol, seed = job
        name = f"ML-1M_{protocol}_seed{seed}"
        command = [sys.executable, str(Path(__file__).with_name("evaluate_profile.py")),
            "--archive", str(ROOT / "vendor_archive"), "--prepared", str(BASE / f"data/common_v1/ML-1M_{protocol}"),
            "--seed", str(seed), "--mf-config", str(output / f"{protocol}_selected_mf.json"),
            "--output", str(evaluation / name)]
        if seed == 0:
            command += ["--factor-file", str(output / f"ML-1M_{protocol}_trial{selected[protocol]['trial']}/factors.npy")]
        with (evaluation / f"{name}.log").open("w") as log:
            code = subprocess.call(command, stdout=log, stderr=subprocess.STDOUT, env=environment)
        result = {"job": name, "condition": "ML-1M_validation_selected", "exit_code": code}
        if code == 0:
            try:
                result["verification"] = verify(evaluation / name)
            except Exception as exc:
                result.update(exit_code=1, verification_error=str(exc))
        write_json(evaluation / f"{name}.exit.json", result)
        print("EVALUATION", result, flush=True)
        return result

    with ThreadPoolExecutor(max_workers=2) as pool:
        results = [f.result() for f in as_completed([pool.submit(evaluate, (protocol, seed))
                   for protocol in ("LLN", "GTS") for seed in range(3)])]
    write_json(evaluation / "queue.json", results)
    code = int(any(r["exit_code"] for r in results))
    (evaluation / "exit_code").write_text(f"{code}\n")
    (output / "exit_code").write_text(f"{code}\n")
    raise SystemExit(code)


if __name__ == "__main__":
    main()
