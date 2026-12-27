"""Summarize independently audited runs; paired users, never unpaired cohorts."""
import argparse
from collections import defaultdict
import csv
import json
from pathlib import Path
import numpy as np
from shared import ROOT, CONDITIONS, VARIANTS, sha, sources, write_json


def read(path):
    return json.loads(path.read_text())


def csv_write(path, rows):
    if not rows:
        return
    with path.open("w") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, default=ROOT/"outputs/audit")
    parser.add_argument("--output", type=Path, default=ROOT/"research/als_vs_ials")
    parser.add_argument("--partial", action="store_true")
    args = parser.parse_args()
    out = args.output
    out.mkdir(parents=True, exist_ok=True)
    records, samples = {}, {}
    proof = dict(partial=args.partial, jobs=0, ranking_rows=0,
                 summarizer_sha256=sha(__file__), source_snapshot=sources())
    per_seed, diagnostics, coverage, choices, mf, intensity = [], [], [], {}, [], []
    for condition in CONDITIONS:
        for stage, seeds in (("valid", (0,)), ("test", (0, 1, 2))):
            for seed in seeds:
                path = args.input/f"{condition}_{stage}_seed{seed}"
                if not (path/"manifest.json").exists():
                    assert args.partial, path
                    continue
                for name, digest in read(path/"manifest.json").items():
                    assert sha(path/name) == digest
                record = read(path/"record.json")
                assert record["source_snapshot"] == sources()
                assert record["audit_sha256"] == sha(Path(__file__).with_name("audit.py"))
                proof["jobs"] += 1
                proof["ranking_rows"] += record["ranking_rows"]
                if stage == "valid":
                    choices[condition] = record["selection"]
                    mf.append(dict(condition=condition, **record["mf"]["mf"],
                                   epoch=record["mf"]["epoch"]))
                    intensity.append(dict(condition=condition, **{
                        k:record["strength_metadata"][k] for k in
                        ("train_mean", "train_min", "train_max", "train_sd", "constant")}))
                    continue
                first = records.setdefault((condition, 0), record)
                for name in ("users", "search_users", "targets_sha256", "selection"):
                    assert record[name] == first[name], (condition, name)
                records[condition, seed] = record
                samples[condition, seed] = dict(np.load(path/"metrics.npz"))
                indices = np.searchsorted(record["users"], record["search_users"])
                for method, array in samples[condition, seed].items():
                    pool = ":pool:" in method or method.startswith("pool_")
                    for scope in (("search",) if pool else ("full", "search")):
                        values = array if pool or scope == "full" else array[indices]
                        per_seed.append(dict(condition=condition, seed=seed, cohort=scope,
                            method=method, n_users=len(values),
                            **{m:float(values[:, j].mean()) for j, m in
                               enumerate(("recall", "ndcg", "latency_s"))}))
                diagnostics += [dict(condition=condition, seed=seed, **d) for d in record["diagnostics"]]
                coverage.append(dict(condition=condition, seed=seed, **record["coverage"]))
    aggregate, grouped = [], defaultdict(list)
    for row in per_seed:
        grouped[row["condition"], row["cohort"], row["method"]].append(row)
    for (condition, scope, method), rows in grouped.items():
        aggregate.append(dict(condition=condition, cohort=scope, method=method,
            n_users=rows[0]["n_users"], n_seeds=len(rows),
            **{name:value for m in ("recall", "ndcg", "latency_s") for name, value in (
                (m, float(np.mean([r[m] for r in rows]))),
                (m+"_sd", float(np.std([r[m] for r in rows], ddof=1)) if len(rows) > 1 else None))}))
    paired = []
    for condition in CONDITIONS:
        if not all((condition, seed) in samples for seed in range(3)):
            continue
        choice = choices[condition]
        comparisons = []
        for first, second in (("C1", "C0"), ("C2", "C1"), ("C3", "C3-bin"),
                              ("C4", "C3"), ("C3", "paper_unit"), ("C3", "A0")):
            for scope, method in (("full", "dot"), ("full", "cos"), ("full", "plan1"),
                                   ("pool", "mcts")):
                comparisons.append(("full" if scope == "full" else "search",
                    f"fixed:{first}:{scope}:{method}", f"fixed:{second}:{scope}:{method}"))
        for track, variants in (("fixed", VARIANTS), ("cal", ("A0", "paper_unit", "C3"))):
            for variant in variants:
                prefix = track+":"+variant
                for base in (prefix+":full:dot", prefix+":full:cos", choice["best_static"]):
                    comparisons.append(("full", prefix+":full:plan1", base))
                for base in (prefix+":pool:greedy", prefix+":pool:plan1", prefix+":pool:cos",
                             prefix+":full:dot", prefix+":full:cos",
                             choice["best_pool_static"], choice["best_static"]):
                    comparisons.append(("search", prefix+":pool:mcts", base))
            for base in (f"{track}:paper_unit:pool:greedy_pre", f"{track}:paper_unit:pool:plan1_pre",
                         f"{track}:paper_unit:full:cos", choice["best_static"]):
                comparisons.append(("search", f"{track}:paper_unit:pool:mcts_pre", base))
        for scope in ("full", "search"):
            group = [c for c in dict.fromkeys(comparisons) if c[0] == scope]
            def sample(method, seed):
                array = samples[condition, seed][method][:, :2]
                if scope == "search" and ":pool:" not in method and not method.startswith("pool_"):
                    rec = records[condition, seed]
                    array = array[np.searchsorted(rec["users"], rec["search_users"])]
                return array
            differences = [np.mean([sample(a, s)-sample(b, s) for s in range(3)], axis=0)
                           for _, a, b in group]
            matrix = np.concatenate(differences, axis=1)
            n = len(matrix)
            rng = np.random.default_rng(20261227)
            boot = np.concatenate([
                (rng.multinomial(n, np.full(n, 1/n), size=250)@matrix)/n
                for _ in range(40)])
            interval = np.quantile(boot, [.025, .975], axis=0)
            for i, (_, method, base) in enumerate(group):
                delta = differences[i]
                for j, metric in enumerate(("recall", "ndcg")):
                    paired.append(dict(condition=condition, cohort=scope, method=method,
                        baseline=base, metric=metric, n_users=n,
                        difference=float(delta[:, j].mean()),
                        ci95_low=float(interval[0, 2*i+j]), ci95_high=float(interval[1, 2*i+j]),
                        users_improved=int(np.sum(delta[:, j] > 1e-14)),
                        users_worse=int(np.sum(delta[:, j] < -1e-14)),
                        unit="seed-averaged users; paired bootstrap10000; exploratory unadjusted"))
    if not args.partial:
        assert proof["jobs"] == 40 and len(samples) == 30 and len(choices) == 10
    for name, rows in (("aggregate", aggregate), ("per_seed", per_seed), ("paired", paired),
                       ("tree_diagnostics", diagnostics), ("coverage", coverage),
                       ("mf_choices", mf), ("intensity", intensity)):
        csv_write(out/(name+".csv"), rows)
    write_json(out/"selections.json", choices)
    proof["test_jobs"] = len(samples)
    proof["validation_jobs"] = len(choices)
    proof["audit_sha256"] = sha(Path(__file__).with_name("audit.py"))
    write_json(out/"verification.json", proof)
    print(json.dumps({k:v for k,v in proof.items() if k != "source_snapshot"}, indent=2))


if __name__ == "__main__":
    main()
