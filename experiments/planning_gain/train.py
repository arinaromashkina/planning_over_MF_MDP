"""Learning curves and validation-selected MF fits; never evaluate test targets."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import time

import numpy as np
import scipy.sparse as sp

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "experiments/archive_comparison"))
from common import finish_manifest, sha, write_json
from matched import Prepared, Recorder
from mf_mdp.study.metrics import stable_rank
from backend import confidences, make_model, host_factors, solve_users, item_residual, objective

OLD = Path("/root/work/mf-mdp-archive-v-paper/data/common_v1")
OFFICIAL = Path("/root/work/mf-mdp-official-data/data/prepared")
DATASETS = ("ML-1M", "KuaiRec", "YAMBDA", "VK_UP", "VK_IP")
GRID = ((48, 40., .1), (64, 5., 1.), (64, 20., 1.), (128, 5., 1.),
        (128, 20., 1.), (128, 5., 10.), (128, 20., 10.), (256, 5., 1.))
CHECKPOINTS = (1, 5, 10, 20, 40, 80)


def data_path(dataset, protocol):
    if dataset in ("ML-1M", "YAMBDA"):
        return OLD / f"{dataset}_{protocol}"
    condition = "KuaiRec_small_gt2" if dataset == "KuaiRec" else dataset + "_official"
    return OFFICIAL / f"{condition}_{protocol}"


def users_for(data, stage, n):
    available = data.arrays[stage + "_users"]
    return np.sort(np.random.default_rng(20261217).choice(available, min(n, len(available)), replace=False))


def evaluate(V, C, data, users, popularity, reg, out):
    U = solve_users(V, C[users], reg)
    pool = data.arrays["pool"]
    W = np.asarray(V[pool], dtype=np.float64)
    norms = np.linalg.norm(W, axis=1)
    pool_lookup = {int(item): j for j, item in enumerate(pool)}
    recorder = Recorder(out, "valid")
    for start in range(0, len(users), 128):
        scores = U[start:start + 128] @ W.T
        for offset, user in enumerate(users[start:start + 128]):
            history, targets = data.root(int(user), "valid")
            row = scores[offset].copy()
            excluded = [pool_lookup[int(i)] for i in np.unique(history) if int(i) in pool_lookup]
            allowed = np.ones(len(pool), dtype=bool)
            allowed[excluded] = False
            ids = pool[allowed]
            values = {"static_dot": row[allowed],
                "static_cos": row[allowed] / np.maximum(norms[allowed] * np.linalg.norm(U[start + offset]), 1e-30),
                "popularity": popularity[ids]}
            for name, value in values.items():
                recorder.emit(int(user), name, stable_rank(ids, value, 10), targets, 0.)
    return recorder.close()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", required=True, choices=DATASETS)
    parser.add_argument("--protocol", required=True, choices=("LLN", "GTS"))
    parser.add_argument("--profile", type=int, default=0)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--epochs", type=int, default=80)
    parser.add_argument("--fit-only", action="store_true")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    profile = GRID[args.profile] if args.profile < len(GRID) else (
        (128, 10., 1.) if args.protocol == "LLN" else (64, 10., .1))
    dim, alpha, reg = profile
    prepared = data_path(args.dataset, args.protocol)
    data = Prepared(prepared)
    train = sp.load_npz(prepared / "train.npz")
    C = confidences(train, alpha)
    popularity = np.asarray(train.sum(0)).ravel()
    users = users_for(data, "valid", 1000)
    config = {"dataset": args.dataset, "protocol": args.protocol, "profile": args.profile,
        "mf": {"factors": dim, "alpha": alpha, "reg": reg, "seed": args.seed, "max_epochs": args.epochs},
        "backend": "implicit0.7.3 GPU float32, CG64; exact float64 validation fold-in",
        "positive_confidence": "1 + alpha * interaction_count; library alpha=1",
        "initialization": "archive normal(0,.01), NumPy default_rng(seed)",
        "validation_users": users.tolist(), "input_manifest_sha256": sha(prepared / "manifest.json"),
        "sources": {p.name: sha(p) for p in Path(__file__).parent.glob("*.py")},
        "fit_only": args.fit_only, "selection": "max validation static_dot nDCG among all fixed checkpoints; ties earlier epoch"}
    write_json(args.output / "config.json", config)
    write_json(args.output / "status.json", {"stage": "training", "epoch": 0})
    model = make_model(train.shape, dim, alpha, reg, args.seed, True, 64)
    model.iterations = args.epochs
    started = time.monotonic()
    curve, best = [], None
    training = (args.output / "training.jsonl").open("w")

    def callback(index, seconds, loss):
        nonlocal best
        epoch = index + 1
        record = {"epoch": epoch, "loss": float(loss), "iteration_seconds": seconds}
        training.write(json.dumps(record) + "\n")
        training.flush()
        write_json(args.output / "status.json", {"stage": "training", "epoch": epoch, "loss": float(loss)})
        if epoch not in CHECKPOINTS and epoch != args.epochs:
            return
        U, V = host_factors(model)
        assert np.isfinite(U).all() and np.isfinite(V).all()
        if epoch in (10, args.epochs):
            record["item_normal_equation_residual"] = item_residual(C, U, V, reg)
            assert record["item_normal_equation_residual"]["max"] < .002, record
            record["independent_loss"] = objective(C, U, V, reg)
            assert abs(record["independent_loss"] - loss) < max(1e-6, .003 * abs(loss)), record
        if not args.fit_only:
            directory = args.output / f"epoch{epoch}"
            directory.mkdir()
            record["metrics"] = evaluate(V, C, data, users, popularity, reg, directory)
            finish_manifest(directory)
            if best is None or record["metrics"]["static_dot"]["ndcg"] > best["metrics"]["static_dot"]["ndcg"]:
                best = record
                np.save(args.output / "best_factors.npy", V)
            if args.profile == 0:
                np.save(args.output / f"factors_epoch{epoch}.npy", V)
        elif epoch == args.epochs:
            np.save(args.output / "best_factors.npy", V)
        curve.append(record)
        write_json(args.output / "curve.json", curve)
        print(args.dataset, args.protocol, args.profile, epoch, record.get("metrics", {}).get("static_dot"), flush=True)

    model.fit(C, show_progress=False, callback=callback)
    training.close()
    write_json(args.output / "selection.json", best if best is not None else {"epoch": args.epochs})
    write_json(args.output / "status.json", {"stage": "completed", "elapsed_s": time.monotonic() - started})
    finish_manifest(args.output)


if __name__ == "__main__":
    main()
