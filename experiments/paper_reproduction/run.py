"""ML-1M diagnostics. Frozen configurations; hyperparameters use validation only."""
from __future__ import annotations

import argparse
import hashlib
import json
import platform
import sys
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from mf_mdp.mf import IALSConfig, train_ials
from mf_mdp.reproduction import Catalog, initial_state, split_events
from mf_mdp.study.metrics import ranking_metrics, stable_rank


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write_json(path, data):
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def load_ml(path):
    with open(path, encoding="latin-1") as f:
        rows = np.loadtxt((line.replace("::", " ") for line in f), dtype=np.int64)
    _, users = np.unique(rows[:, 0], return_inverse=True)
    item_ids, items = np.unique(rows[:, 1], return_inverse=True)
    positive = rows[:, 2] >= 4
    events = np.column_stack([users[positive], items[positive], rows[positive, 3]])
    return events, int(users.max() + 1), len(item_ids)


def roots(split, holdout):
    targets = split.valid if holdout == "valid" else split.test
    for user in sorted(targets):
        history = split.histories[user]
        if holdout == "test":
            history = np.concatenate([history, split.metadata["validation_history"][user]]).astype(np.int64)
        relevant = set(targets[user].tolist()) - set(history.tolist())
        if relevant:
            yield user, history, relevant


def evaluate(catalog, split, holdout, cfg, out, limit=0, selected=None):
    totals, counts = {}, {}
    sample = list(roots(split, holdout))
    if limit:
        ids = np.sort(np.random.default_rng(20261216).choice(len(sample), min(limit, len(sample)), replace=False))
        sample = [sample[i] for i in ids]
    gram = catalog.V.T @ catalog.V
    start = time.perf_counter()
    with (out / f"{holdout}_rankings.jsonl").open("w") as f:
        for index, (user, history, targets) in enumerate(sample):
            for convention in ("paper", "archive_history"):
                state = initial_state(catalog.V, history, cfg.alpha, cfg.lam, convention, gram)
                items = catalog.available(state)
                rankings = {
                    f"{convention}/static_{sim}": stable_rank(items, catalog.scores(state, items, sim), 10)
                    for sim in ("dot", "cos")}
                for timing in ("pre", "post"):
                    for sim in ("dot", "cos"):
                        method = f"{convention}/plan1_{timing}_{sim}"
                        etas = [selected[method]] if selected else [.1, 1.]
                        for eta in etas:
                            key = f"{method}/eta{eta:g}"
                            rankings[key] = stable_rank(items, catalog.values(state, items, sim, eta, timing), 10)
                for method, ranking in rankings.items():
                    result = ranking_metrics(ranking, targets)
                    # Preserve the old capped denominator only as a named diagnostic.
                    result["capped_recall_legacy"] = sum(i in targets for i in ranking) / min(10, len(targets))
                    totals.setdefault(method, {key: 0. for key in result})
                    counts[method] = counts.get(method, 0) + 1
                    for key, value in result.items():
                        totals[method][key] += value
                    f.write(json.dumps({"user": user, "method": method, "ranking": ranking,
                                        "targets": sorted(targets), **result}) + "\n")
            if (index + 1) % 500 == 0:
                print(f"{holdout}: {index+1}/{len(sample)} users, {time.perf_counter()-start:.1f}s", flush=True)
                write_json(out / "status.json", {"stage": holdout, "completed_users": index + 1,
                                                "total_users": len(sample)})
    result = {method: {**{k: v / counts[method] for k, v in values.items()},
                       "n_users": counts[method]} for method, values in totals.items()}
    write_json(out / f"{holdout}_metrics.json", result)
    return result


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--ratings", required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--protocol", choices=["lln", "gts"], required=True)
    p.add_argument("--n", type=int, default=5)
    p.add_argument("--profile", choices=["legacy", "archive"], required=True)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--limit-users", type=int, default=0)
    args = p.parse_args()
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=False)
    started = time.perf_counter()
    try:
        events, n_users, n_items = load_ml(args.ratings)
        split = split_events(events, args.protocol, args.n)
        cfg = (IALSConfig(dim=64, alpha=40., lam=1., n_iter=20, init_scale=.05)
               if args.profile == "legacy" else
               IALSConfig(dim=48, alpha=40., lam=.1, n_iter=10, init_scale=.01))
        # Train on active columns only; unseen native-catalog items have zero vectors.
        active = np.unique(split.train[:, 1])
        pairs = split.train.copy()
        pairs[:, 1] = np.searchsorted(active, pairs[:, 1])
        sources = [Path(__file__), ROOT / "src/mf_mdp/reproduction.py", ROOT / "src/mf_mdp/mf.py",
                   ROOT / "src/mf_mdp/mdp.py", ROOT / "src/mf_mdp/study/metrics.py"]
        meta = {"arguments": vars(args), "mf": asdict(cfg), "data_sha256": sha(args.ratings),
                "sources": {str(x.relative_to(ROOT)): sha(x) for x in sources},
                "python": sys.version, "numpy": np.__version__, "platform": platform.platform(),
                "n_users": n_users, "n_items": n_items, "n_active_items": len(active),
                "train_positives": len(pairs), "n_valid": len(split.valid), "n_test": len(split.test),
                "split": {k: v for k, v in split.metadata.items() if k != "validation_history"},
                "train_pairs_sha256": hashlib.sha256(split.train.astype('<i8').tobytes()).hexdigest(),
                "test_root_includes_validation": True, "candidate_pool": "all nonzero native-catalog factors"}
        write_json(out / "config.json", meta)
        write_json(out / "status.json", {"stage": "training"})
        print(f"training {args.profile} {args.protocol} n={args.n} seed={args.seed}, {len(pairs)} positives", flush=True)
        _, compact = train_ials(pairs, n_users, len(active), cfg, args.seed)
        V = np.zeros((n_items, cfg.dim))
        V[active] = compact
        np.save(out / "factors.npy", V)
        print(f"training done: {time.perf_counter()-started:.1f}s", flush=True)
        catalog = Catalog(V)
        valid = evaluate(catalog, split, "valid", cfg, out, args.limit_users)
        selected = {}
        for method in valid:
            if "/eta" not in method:
                continue
            base, eta = method.rsplit("/eta", 1)
            previous = selected.get(base)
            if previous is None or valid[method]["ndcg"] > valid[f"{base}/eta{previous:g}"]["ndcg"]:
                selected[base] = float(eta)
        write_json(out / "validation_selection.json", {"criterion": "mean user nDCG@10; ties smaller eta",
                                                       "selected_eta": selected})
        evaluate(catalog, split, "test", cfg, out, args.limit_users, selected)
        write_json(out / "status.json", {"stage": "completed", "elapsed_s": time.perf_counter()-started})
        write_json(out / "manifest.json", {p.name: sha(p) for p in out.iterdir() if p.is_file()})
        print(f"completed {out}: {time.perf_counter()-started:.1f}s", flush=True)
    except Exception:
        write_json(out / "status.json", {"stage": "failed", "elapsed_s": time.perf_counter()-started})
        raise


if __name__ == "__main__":
    main()
