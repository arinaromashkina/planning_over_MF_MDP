"""Matched tree diagnostic on a frozen baseline run; no new model training."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import time

import numpy as np

from run import ROOT, load_ml, roots, sha, write_json
from mf_mdp.reproduction import Catalog, SearchConfig, initial_state, search, split_events
from mf_mdp.study.metrics import ranking_metrics


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--base", required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--limit-users", type=int, default=256)
    p.add_argument("--simulations", type=int, default=128)
    args = p.parse_args()
    base, out = Path(args.base), Path(args.output)
    out.mkdir(parents=True, exist_ok=False)
    meta = json.loads((base / "config.json").read_text())
    manifest = json.loads((base / "manifest.json").read_text())
    assert sha(base / "factors.npy") == manifest["factors.npy"]
    assert sha(meta["arguments"]["ratings"]) == meta["data_sha256"]
    events, _, _ = load_ml(meta["arguments"]["ratings"])
    split = split_events(events, meta["arguments"]["protocol"], meta["arguments"]["n"])
    catalog = Catalog(np.load(base / "factors.npy"))
    gram = catalog.V.T @ catalog.V
    selected = json.loads((base / "validation_selection.json").read_text())["selected_eta"]
    config = {"arguments": vars(args), "base_config_sha256": sha(base / "config.json"),
              "factor_sha256": manifest["factors.npy"], "baseline": meta,
              "sources": {str(x.relative_to(ROOT)): sha(x) for x in
                          (Path(__file__), ROOT / "src/mf_mdp/reproduction.py")},
              "search": {"width": 20, "horizon": 10, "gamma": .95, "c_uct": .3,
                         "simulations": args.simulations, "eta": "pre-cos Plan1 validation choice"},
              "selection": "fixed diagnostic tree budget; not selected on test"}
    write_json(out / "config.json", config)
    started = time.perf_counter()
    tree_stats = {}
    for holdout in ("valid", "test"):
        eligible = list(roots(split, holdout))
        indices = np.sort(np.random.default_rng(20261216).choice(len(eligible), min(args.limit_users, len(eligible)), replace=False))
        sample = [eligible[i] for i in indices]
        user_ids = {row[0] for row in sample}
        totals, counts = {}, {}

        def record(row, output):
            method = row["method"]
            totals.setdefault(method, {k: 0. for k in ("recall", "ndcg", "capped_recall_legacy")})
            counts[method] = counts.get(method, 0) + 1
            for key in totals[method]:
                totals[method][key] += row[key]
            output.write(json.dumps(row) + "\n")

        diagnostics = []
        with (out / f"{holdout}_rankings.jsonl").open("w") as output:
            # Copy the exact baselines for this cohort, including all validation eta arms.
            with (base / f"{holdout}_rankings.jsonl").open() as source:
                for line in source:
                    row = json.loads(line)
                    if row["user"] in user_ids:
                        record(row, output)
            for index, (user, history, targets) in enumerate(sample):
                for convention in ("paper", "archive_history"):
                    state = initial_state(catalog.V, history, meta["mf"]["alpha"], meta["mf"]["lam"], convention, gram)
                    eta = selected[f"{convention}/plan1_pre_cos"]
                    cfg = SearchConfig(simulations=args.simulations, eta=eta)
                    t0 = time.perf_counter()
                    ranking, stats = search(catalog, state, cfg)
                    stats.update(user=user, convention=convention, elapsed_s=time.perf_counter()-t0)
                    diagnostics.append(stats)
                    metrics = ranking_metrics(ranking, targets)
                    metrics["capped_recall_legacy"] = sum(i in targets for i in ranking) / min(10, len(targets))
                    assert not set(ranking) & set(history.tolist())
                    record({"user": user, "method": f"{convention}/plank_pre_cos",
                            "ranking": ranking, "targets": sorted(targets), **metrics}, output)
                if (index + 1) % 32 == 0:
                    write_json(out / "status.json", {"stage": holdout, "completed_users": index + 1,
                                                    "total_users": len(sample)})
                    print(f"{holdout} {index+1}/{len(sample)} {time.perf_counter()-started:.1f}s", flush=True)
        result = {m: {**{k: v / counts[m] for k, v in values.items()}, "n_users": counts[m]}
                  for m, values in totals.items()}
        assert all(n == len(sample) for n in counts.values()), "Unmatched baseline cohort"
        write_json(out / f"{holdout}_metrics.json", result)
        tree_stats[holdout] = diagnostics
    write_json(out / "tree_stats.json", tree_stats)
    write_json(out / "status.json", {"stage": "completed", "elapsed_s": time.perf_counter()-started})
    write_json(out / "manifest.json", {p.name: sha(p) for p in out.iterdir() if p.is_file()})
    print(f"completed {out}: {time.perf_counter()-started:.1f}s", flush=True)


if __name__ == "__main__":
    main()
