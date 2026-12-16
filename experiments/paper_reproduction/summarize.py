"""Verified three-seed tables, retaining every diagnostic condition."""
import argparse
import csv
import hashlib
import json
from collections import defaultdict
from pathlib import Path
import statistics

import numpy as np

from verify import verify


def canonical(method):
    return method.split("/eta")[0]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--baseline", required=True)
    parser.add_argument("--tree", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)
    records, sources = [], {}
    paired = defaultdict(lambda: defaultdict(list))
    for kind, root in (("baseline", Path(args.baseline)), ("tree", Path(args.tree))):
        for directory in sorted(root.glob("*_seed*")):
            if not directory.is_dir() or not (directory / "manifest.json").exists():
                continue
            verification = verify(directory)
            config = json.loads((directory / "config.json").read_text())
            original = config if kind == "baseline" else config["baseline"]
            run_args = original["arguments"]
            split = run_args["protocol"] + (str(run_args["n"]) if run_args["protocol"] == "lln" else "")
            seed = run_args["seed"]
            sources[str(directory)] = {"manifest_sha256": hashlib.sha256((directory / "manifest.json").read_bytes()).hexdigest(),
                                       "verification": verification, "config": config}
            metrics = json.loads((directory / "test_metrics.json").read_text())
            for method, values in metrics.items():
                records.append({"stage": kind, "profile": run_args["profile"], "split": split,
                                "cohort": "full" if kind == "baseline" else "paired256",
                                "seed": seed, "method": canonical(method), **values})
            user_metrics = defaultdict(dict)
            with (directory / "test_rankings.jsonl").open() as f:
                for line in f:
                    row = json.loads(line)
                    user_metrics[canonical(row["method"])][row["user"]] = np.array([row["recall"], row["ndcg"]])
            for convention in ("paper", "archive_history"):
                contrasts = [("plan1_pre_cos", "static_dot"), ("plan1_pre_cos", "static_cos")]
                if kind == "tree":
                    contrasts += [("plank_pre_cos", "static_dot"), ("plank_pre_cos", "plan1_pre_cos")]
                for method, control in contrasts:
                    a, b = user_metrics[f"{convention}/{method}"], user_metrics[f"{convention}/{control}"]
                    assert a.keys() == b.keys()
                    key = (kind, run_args["profile"], split, convention, f"{method}-{control}")
                    for user in a:
                        paired[key][user].append(a[user] - b[user])
            if kind == "baseline":
                # Fixed versus seed-varying 150-user evaluation. Archive uses 150;
                # this is a sampling diagnostic, not the paper's recovered cohort.
                rows = defaultdict(list)
                with (directory / "test_rankings.jsonl").open() as f:
                    for line in f:
                        row = json.loads(line)
                        rows[canonical(row["method"])].append(row)
                for cohort, sample_seed in (("fixed150", 20261216), ("varying150", seed)):
                    users = sorted({row["user"] for row in next(iter(rows.values()))})
                    chosen = set(np.random.default_rng(sample_seed).permutation(users)[:150].tolist())
                    for method, method_rows in rows.items():
                        selected = [r for r in method_rows if r["user"] in chosen]
                        records.append({"stage": kind, "profile": run_args["profile"], "split": split,
                                        "cohort": cohort, "seed": seed, "method": method,
                                        "n_users": len(selected), **{m: statistics.mean(r[m] for r in selected)
                                        for m in ("recall", "ndcg", "capped_recall_legacy")}})
    groups = defaultdict(list)
    for row in records:
        key = tuple(row[k] for k in ("stage", "profile", "split", "cohort", "method"))
        groups[key].append(row)
    aggregate = []
    for key, group in sorted(groups.items()):
        assert len({r["seed"] for r in group}) == len(group), key
        row = dict(zip(("stage", "profile", "split", "cohort", "method"), key))
        row.update(n_seeds=len(group), n_users_min=min(r["n_users"] for r in group),
                   n_users_max=max(r["n_users"] for r in group))
        for m in ("recall", "ndcg", "capped_recall_legacy"):
            row[m] = statistics.mean(r[m] for r in group)
            row[m + "_sd"] = statistics.stdev(r[m] for r in group) if len(group) > 1 else None
        aggregate.append(row)
    for name, rows in (("aggregate", aggregate), ("per_seed", records)):
        if rows:
            with (out / f"{name}.csv").open("w") as f:
                writer = csv.DictWriter(f, fieldnames=list(rows[0]))
                writer.writeheader()
                writer.writerows(rows)
    (out / "sources.json").write_text(json.dumps(sources, indent=2) + "\n")
    contrast_rows = []
    for key, users in sorted(paired.items()):
        # Only complete three-seed, same-user contrasts. No seed-user pseudoreplication.
        if not all(len(values) == 3 for values in users.values()):
            continue
        differences = np.array([np.mean(values, axis=0) for _, values in sorted(users.items())])
        rng = np.random.default_rng(20261216)
        sampled = np.concatenate([differences[rng.integers(len(differences), size=(100, len(differences)))].mean(1)
                                  for _ in range(50)])
        lo, hi = np.quantile(sampled, [.025, .975], axis=0)
        row = dict(zip(("stage", "profile", "split", "convention", "contrast"), key))
        row.update(n_users=len(differences), n_seeds=3)
        for i, metric in enumerate(("recall", "ndcg")):
            row.update({metric + "_delta": float(differences[:, i].mean()),
                        metric + "_ci_low": float(lo[i]), metric + "_ci_high": float(hi[i])})
        contrast_rows.append(row)
    if contrast_rows:
        with (out / "contrasts.csv").open("w") as f:
            writer = csv.DictWriter(f, fieldnames=list(contrast_rows[0]))
            writer.writeheader()
            writer.writerows(contrast_rows)
    print(json.dumps({"runs_verified": len(sources), "metric_rows": sum(s["verification"]["rows_checked"] for s in sources.values()),
                      "aggregate_conditions": len(aggregate), "complete_three_seed_conditions": sum(r["n_seeds"] == 3 for r in aggregate)}))


if __name__ == "__main__":
    main()
