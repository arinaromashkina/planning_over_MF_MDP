"""Fixed-factor C0--C4 validation/test comparison with independently saved rankings."""
from __future__ import annotations
import argparse
from dataclasses import asdict
from pathlib import Path
import json
import time
import numpy as np
import pandas as pd

from mf_mdp.study.data import load_events, split_events, factor_training, history_for_root
from mf_mdp.study.ials import Confidence, FactorSpace, Pair, train_count_ials
from mf_mdp.study.metrics import ranking_metrics, stable_rank
from common import sha, write_json, code_hashes, environment, complete_manifest


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", required=True)
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--protocol", choices=["LLN", "GTS"], required=True)
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--max-roots", type=int, default=1000)
    parser.add_argument("--dim", type=int, default=64)
    parser.add_argument("--iterations", type=int, default=15)
    parser.add_argument("--role", choices=["V", "T"], default="V")
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    out = Path(args.out); out.mkdir(parents=True, exist_ok=False)
    started = time.monotonic()
    config = vars(args)
    manifest = {"spec_version": "1.0", "owner": "A05", "track": "study", "evidence": "LIST",
                "status": "running", "stage": "validation" if args.role == "V" else "test",
                "config": config, "code": code_hashes(), "environment": environment(),
                "data_sha256": sha(args.data), "limitations": ["No confirmatory claim from validation"]}
    write_json(out / "manifest.json", manifest)
    e = load_events(args.data, args.dataset)
    split = split_events(e, args.protocol)
    pairs, users, items = factor_training(split)
    if not len(items):
        raise ValueError("Empty F factor catalog")
    roots = split.roots(args.role)
    n_eligible = len(roots)
    # Sampling is independent of model and training seed; all seeds share users.
    rng = np.random.default_rng(2026)
    if args.max_roots and len(roots) > args.max_roots:
        roots = [roots[j] for j in sorted(rng.choice(len(roots), args.max_roots, replace=False))]
    if not roots:
        raise ValueError("No eligible roots")
    write_json(out / "status.json", {"stage": "training_factors", "n_roots": len(roots)})
    factor_start = time.monotonic()
    _, V = train_count_ials(pairs, len(users), len(items), args.dim, iterations=args.iterations, seed=args.seed)
    factor_seconds = time.monotonic() - factor_start
    np.savez_compressed(out / "factors.npz", V=V, items=items, users=users)
    space = FactorSpace(V, .1, items)
    item_map = {int(i): j for j, i in enumerate(items)}
    fit_strength = e.strength[(split.roles == 0) & e.positive]
    finite = fit_strength[np.isfinite(fit_strength)]
    mu = float(finite.mean()) if len(finite) else 1.
    if mu <= 0:
        raise ValueError("Nonpositive F mean strength")
    popularity = np.bincount(pairs[:, 1], minlength=len(items))
    retrieval_catalog = np.arange(len(items))
    if args.dataset in ("YAMBDA", "VK_IP", "VK_UP"):
        retrieval_catalog = np.array(stable_rank(retrieval_catalog, popularity.astype(float), 5000))
    configs = {name: Confidence(name, strength_mean=mu) for name in ("C0", "C1", "C2", "C3", "C3-bin", "C4")}
    rankings, metrics, diagnostics, targets_rows, pool_rows, root_rows = [], [], [], [], [], []
    identities = {"C2_equals_C3bin_alpha1": True, "C4_unit_equals_C3": True,
                  "C3_equals_C3bin_on_binary_histories": True, "C1_minus_C0_precision": True}
    for j, root in enumerate(roots):
        history, strength = history_for_root(e, root.prefix, item_map)
        excluded = set(e.item[root.prefix].tolist())
        available = np.array([i for i in retrieval_catalog if int(items[i]) not in excluded], dtype=int)
        states = {name: space.from_history(history, cfg, strength) for name, cfg in configs.items()}
        ref_scores = space.score_many(states["C3"], available, configs["C3"])
        pool = np.array(stable_rank(available, ref_scores["cos"], 100), dtype=int)
        root_rows.append({"root_id": root.root_id, "user_key": root.user, "history_len": len(history),
                          "repeat_positive": len(history) > len(set(history.tolist())), "role": root.role,
                          "n_targets": len(root.targets), "n_available": len(available),
                          "catalog_target_coverage": len(root.targets & set(items.tolist())) / len(root.targets)})
        targets_rows.extend({"root_id": root.root_id, "item_key": i} for i in sorted(root.targets))
        pool_rows.extend({"root_id": root.root_id, "rank": rank + 1, "item_key": int(items[i])}
                         for rank, i in enumerate(pool))
        if j < 50:
            unit = space.from_history(history, Confidence("C4"), np.ones(len(history)))
            identities["C4_unit_equals_C3"] &= bool(np.allclose(unit.u, states["C3"].u))
            binary = space.from_history(history, Confidence("C3-bin", alpha=1))
            identities["C2_equals_C3bin_alpha1"] &= bool(np.allclose(binary.u, states["C2"].u))
            if len(history) == len(set(history.tolist())):
                identities["C3_equals_C3bin_on_binary_histories"] &= bool(np.allclose(states["C3"].u, states["C3-bin"].u))
            unseen = np.setdiff1d(np.arange(len(V)), history)
            diff = np.linalg.inv(states["C1"].P) - np.linalg.inv(states["C0"].P)
            identities["C1_minus_C0_precision"] &= bool(np.allclose(diff, V[unseen].T @ V[unseen], atol=1e-8))
        for name, state in states.items():
            for pool_name, candidates in (("common_root", pool), ("full_catalog", available)):
                values = space.score_many(state, candidates, configs[name])
                if pool_name == "full_catalog" and name != "C3":
                    continue
                for method, scores in (("static_dot", values["dot"]), ("static_cos", values["cos"]),
                                       ("plan1_dot", values["dot"] + .1 / (1 + abs(values["self_shift"]))),
                                       ("plan1_cos", values["cos"] + .1 / (1 + abs(values["self_shift"]))),
                                       ("pop", popularity[candidates].astype(float))):
                    if method == "pop" and name != "C3":
                        continue
                    tic = time.perf_counter_ns()
                    recs = stable_rank(candidates, scores, 10)
                    score_ns = time.perf_counter_ns() - tic
                    keys = [int(items[i]) for i in recs]
                    method_id = f"{name}.{method}.{pool_name}"
                    result = ranking_metrics(keys, root.targets, pool=set(items[candidates].tolist()))
                    metrics.append(dict(root_id=root.root_id, user_key=root.user, seed=args.seed,
                                        method_id=method_id, **result))
                    rankings.extend(dict(root_id=root.root_id, user_key=root.user, seed=args.seed,
                                         method_id=method_id, rank=rank + 1, item_key=key)
                                    for rank, key in enumerate(keys))
                if pool_name == "common_root":
                    diagnostics.append({"root_id": root.root_id, "scheme": name,
                                        "u_norm": float(np.linalg.norm(state.u)), "trace_P": float(np.trace(state.P)),
                                        "leverage_median": float(np.median(values["leverage"])) if len(candidates) else 0.,
                                        "shift_median": float(np.median(abs(values["self_shift"]))) if len(candidates) else 0.})
        if (j + 1) % 50 == 0:
            write_json(out / "status.json", {"stage": "ranking", "completed": j + 1, "total": len(roots)})
            print(f"{args.dataset}/{args.protocol}/seed{args.seed}: {j+1}/{len(roots)}", flush=True)
    for name, rows in (("rankings", rankings), ("metrics", metrics), ("state_diagnostics", diagnostics),
                       ("targets", targets_rows), ("candidates", pool_rows), ("roots", root_rows)):
        pd.DataFrame(rows).to_parquet(out / f"{name}.parquet", index=False)
    summary = pd.DataFrame(metrics).groupby("method_id")[["recall", "ndcg", "reachable_recall", "target_coverage"]].mean()
    summary.to_csv(out / "summary.csv")
    write_json(out / "checks.json", identities)
    if not all(identities.values()):
        raise AssertionError("Confidence identity failed")
    write_json(out / "split_manifest.json", {"split_id": split.id, "boundaries": split.boundaries,
        "window_events": {name: int(np.sum(split.roles == i)) for i, name in enumerate(["F", "L", "V", "T"])},
        "eligible_roots": n_eligible, "evaluated_roots": len(roots), "factor_items": len(items),
        "factor_users": len(users), "F_strength_mean": mu, "exposure_known": e.exposure_known,
        "unique_positive_pairs": len(np.unique(pairs, axis=0)), "positive_events_F": len(pairs)})
    manifest.update(wall_seconds=time.monotonic()-started, factor_seconds=factor_seconds,
                    factors_id=space.id, split_id=split.id, n_roots=len(roots), seed=args.seed)
    write_json(out / "status.json", {"stage": "completed", "completed": len(roots)})
    complete_manifest(out, manifest)
    print(summary.to_string(), flush=True)


if __name__ == "__main__":
    main()
