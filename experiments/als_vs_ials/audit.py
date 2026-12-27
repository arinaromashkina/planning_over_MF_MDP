"""Independently verify every ranking, frozen input and validation selection."""
import argparse
from collections import defaultdict
import hashlib
import json
import math
from pathlib import Path
import time
import numpy as np
from shared import (ROOT, CONDITIONS, VARIANTS, sources, sha, prepared, factor_path,
                    selection, cohort, search_cohort, write_json, finish_manifest)
from matched import Prepared


def read(path):
    return json.loads(path.read_text())


def verify_manifest(path):
    manifest = read(path/"manifest.json")
    for name, digest in manifest.items():
        assert sha(path/name) == digest, (path, name)
    return len(manifest)


def full_methods():
    methods = ["popularity", "item_norm"]
    for variant in VARIANTS:
        methods += [f"fixed:{variant}:full:{m}" for m in
                    ("dot", "cos", "plan1_dot", "plan1_cos", "plan1")]
    return methods+["fixed:paper_unit:full:plan1_pre"]


def static_methods():
    return ["popularity", "item_norm"] + [
        f"fixed:{v}:full:{m}" for v in VARIANTS for m in ("dot", "cos")]


def audit_job(path, target, data, strength_meta):
    cfg = read(path/"config.json")
    stage, condition, seed = cfg["stage"], cfg["condition"], cfg["seed"]
    assert read(path.parent/(path.name+".exit.json"))["exit_code"] == 0
    hashes = verify_manifest(path)
    assert read(path/"status.json")["stage"] == "completed" and not cfg["smoke"]
    assert cfg["sources"] == sources()
    assert cfg["protocol_sha256"] == sha(ROOT/"research/als_vs_ials/PROTOCOL.md")
    assert cfg["input_manifest_sha256"] == sha(data.path/"manifest.json")
    assert cfg["strength_manifest_sha256"] == sha(ROOT/"data/strengths"/condition/"manifest.json")
    factor = factor_path(condition, seed)
    assert cfg["factor_sha256"] == sha(factor)
    assert cfg["factor_sha256"] == read(factor.parent/"manifest.json")[factor.name]
    fit = read(factor.parent/"config.json")
    assert fit["input_manifest_sha256"] == cfg["input_manifest_sha256"]
    assert fit["mf"]["seed"] == seed and cfg["mf"] == selection(condition)
    for key in ("factors", "alpha", "reg"):
        assert fit["mf"][key] == cfg["mf"]["mf"][key]
    if seed:
        assert fit["mf"]["max_epochs"] == cfg["mf"]["epoch"]
    else:
        assert cfg["factor_sha256"] == cfg["mf"]["factor_sha256"]
    users = cohort(data, stage).tolist()
    search_users = sorted(search_cohort(users))
    assert cfg["users"] == users and cfg["search_users"] == search_users
    target_sets, consumed, counts = {}, {}, {}
    for user in users:
        history, labels = data.root(user, stage)
        target_sets[user], consumed[user], counts[user] = labels, set(history), len(history)
    pool_set = set(data.arrays["pool"])
    arrays, ranking_arrays, seen, tree = {}, {}, {}, defaultdict(list)
    indices = {}
    metrics = read(path/(stage+"_metrics.json"))
    discounts = np.array([1/math.log2(j+2) for j in range(10)])
    common_pools = {}
    rows = 0
    for name in metrics:
        expected = search_users if (":pool:" in name or name.startswith("pool_")) else users
        indices[name] = {u:i for i,u in enumerate(expected)}
        arrays[name] = np.full((len(expected), 3), np.nan)
        ranking_arrays[name] = np.full((len(expected), 10), -1, dtype=np.int64)
        seen[name] = set()
    with (path/(stage+"_rankings.jsonl")).open() as handle:
        for line in handle:
            row = json.loads(line)
            method, user = row["method"], row["user"]
            assert method in metrics and user in indices[method] and user not in seen[method]
            seen[method].add(user)
            ranking, labels = row["ranking"], target_sets[user]
            assert row["targets"] == sorted(labels) and labels
            assert len(ranking) == len(set(ranking)) and len(ranking) <= 10
            assert set(ranking) <= pool_set and not set(ranking)&consumed[user]
            hit = np.array([item in labels for item in ranking])
            recall = float(hit.sum())/len(labels)
            ndcg = float(discounts[:len(ranking)]@hit)/discounts[:min(10, len(labels))].sum()
            assert abs(row["recall"]-recall) < 1e-12
            assert abs(row["ndcg"]-ndcg) < 1e-12
            index = indices[method][user]
            arrays[method][index] = recall, ndcg, row["latency_s"]
            ranking_arrays[method][index, :len(ranking)] = ranking
            if ":pool:" in method or method.startswith("pool_"):
                pool = row["search_pool"]
                assert pool == sorted(set(pool)) and len(pool) <= 150
                assert set(pool) <= pool_set and not set(pool)&consumed[user]
                assert set(ranking) <= set(pool)
                assert common_pools.setdefault(user, pool) == pool
            if "tree" in row:
                diag = row["tree"]
                assert diag["searched_length"]+diag["tail_length"] == len(ranking)
                if "mcts" in method:
                    assert 0 < diag["searched_length"] <= diag["max_depth"] <= 10
                else:
                    assert diag["searched_length"] == 0
                tree[method].append(diag)
            rows += 1
    for method, array in arrays.items():
        assert seen[method] == set(indices[method])
        assert np.isfinite(array).all()
        assert len(array) == metrics[method]["n_users"]
        for j, metric in enumerate(("recall", "ndcg", "latency_s")):
            assert abs(float(array[:, j].mean())-metrics[method][metric]) < 1e-12
    fixed_full = full_methods()
    fixed_pool = ["pool_popularity", "pool_item_norm"]
    fixed_pool += [n.replace(":full:", ":pool:") for n in fixed_full if n.startswith("fixed:")]
    fixed_pool += [f"fixed:{v}:pool:{m}" for v in VARIANTS for m in ("greedy", "mcts")]
    fixed_pool += ["fixed:paper_unit:pool:"+m for m in ("greedy_pre", "mcts_pre")]
    expected_methods = fixed_full+fixed_pool
    valid_path = path.parent/(condition+"_valid_seed0")
    choice = read(valid_path/"selection.json")
    if stage == "valid":
        assert seed == 0
        expected_methods += [f"grid:{v}:m{m:g}:e{e:g}" for v in ("A0", "paper_unit", "C3")
                             for m in (.1, 1., 10., 100.) for e in (0., .1, 1.)]
        for variant in ("A0", "paper_unit", "C3"):
            m, e = max(((m, e) for m in (.1, 1., 10., 100.) for e in (0., .1, 1.)),
                       key=lambda pair:metrics[f"grid:{variant}:m{pair[0]:g}:e{pair[1]:g}"]["ndcg"])
            assert choice["calibration"][variant] == dict(multiplier=m, eta=e)
        statics = static_methods()
        assert choice["best_static"] == max(statics, key=lambda n:metrics[n]["ndcg"])
        pool_statics = ["pool_popularity", "pool_item_norm"] + [
            n.replace(":full:", ":pool:") for n in statics if n.startswith("fixed:")]
        assert choice["best_pool_static"] == max(pool_statics, key=lambda n:metrics[n]["ndcg"])
        prior = read(factor.parent/f"epoch{cfg['mf']['epoch']}"/"valid_metrics.json")
        for old, new in (("static_dot", "fixed:C3:full:dot"),
                         ("static_cos", "fixed:C3:full:cos"), ("popularity", "popularity")):
            for metric in ("recall", "ndcg"):
                assert abs(prior[old][metric]-metrics[new][metric]) < 1e-12, (condition, old)
    else:
        assert cfg["selection_sha256"] == sha(valid_path/"selection.json")
        expected_methods += [n.replace("fixed:", "cal:") for n in fixed_full+fixed_pool
                             if n.split(":")[1:2] in (["A0"], ["paper_unit"], ["C3"])]
    assert set(metrics) == set(expected_methods), (set(metrics)-set(expected_methods), set(expected_methods)-set(metrics))
    # Algebraic identities must hold for the actual saved recommendations.
    for scope in ("full", "pool"):
        for method in ("dot", "cos"):
            np.testing.assert_array_equal(ranking_arrays[f"fixed:C3:{scope}:{method}"],
                                          ranking_arrays[f"fixed:paper_unit:{scope}:{method}"])
    if strength_meta["constant"]:
        for method, ranking in ranking_arrays.items():
            if method.startswith("fixed:C4:"):
                np.testing.assert_array_equal(ranking, ranking_arrays[method.replace(":C4:", ":C3:")])
    for method, ranking in ranking_arrays.items():
        if not method.startswith("fixed:A0:"):
            continue
        for user, index in indices[method].items():
            if counts[user] == len(consumed[user]):
                np.testing.assert_array_equal(ranking[index],
                    ranking_arrays[method.replace(":A0:", ":C0:")][index])
    total = sum(len(target_sets[u]) for u in users)
    covariance = read(path/"coverage.json")
    for name, expected in {
        "target_pairs":total,
        "seen_pair_fraction":sum(len(target_sets[u]&consumed[u]) for u in users)/total,
        "available_pair_fraction":sum(len(target_sets[u]&pool_set-consumed[u]) for u in users)/total,
        "search_target_pair_fraction":sum(len(target_sets[u]&set(common_pools[u])) for u in search_users)/
                                     sum(len(target_sets[u]) for u in search_users),
        "mean_recall_ceiling":np.mean([min(10, len(target_sets[u]&pool_set-consumed[u]))/len(target_sets[u])
                                      for u in users])}.items():
        assert abs(covariance[name]-expected) < 1e-12, name
    diagnostics = []
    for method, details in tree.items():
        if "mcts" not in method:
            continue
        for base in (method.replace("mcts", "greedy"), choice["best_pool_static"]):
            a, b = ranking_arrays[method], ranking_arrays[base]
            diagnostics.append(dict(method=method, baseline=base,
                same_order_fraction=float(np.mean(np.all(a == b, axis=1))),
                same_set_fraction=float(np.mean(np.all(np.sort(a, axis=1) == np.sort(b, axis=1), axis=1))),
                searched_length=float(np.mean([d["searched_length"] for d in details])),
                tail_length=float(np.mean([d["tail_length"] for d in details])),
                max_depth=float(np.mean([d["max_depth"] for d in details]))))
    target.mkdir(parents=True, exist_ok=False)
    # Compact per-user audit evidence remains outside git.
    np.savez_compressed(target/"metrics.npz", **arrays)
    write_json(target/"record.json", dict(
        job=path.name, condition=condition, seed=seed, stage=stage, ranking_rows=rows,
        input_manifest_sha256=cfg["input_manifest_sha256"], factor_sha256=cfg["factor_sha256"],
        evaluation_manifest_sha256=sha(path/"manifest.json"), config_sha256=sha(path/"config.json"),
        source_snapshot=cfg["sources"], hashes=hashes, audit_sha256=sha(__file__),
        users=users, search_users=search_users,
        targets_sha256=hashlib.sha256(json.dumps({u:sorted(target_sets[u]) for u in users},
                                               sort_keys=True).encode()).hexdigest(),
        metrics=metrics, selection=choice, mf=cfg["mf"], coverage=covariance,
        diagnostics=diagnostics, strength_metadata=strength_meta))
    finish_manifest(target)
    print("verified", path.name, rows, flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--watch", action="store_true")
    args = parser.parse_args()
    evaluation, out = ROOT/"outputs/evaluation", ROOT/"outputs/audit"
    out.mkdir(exist_ok=True)
    pending = {f"{c}_{s}_seed{k}" for c in CONDITIONS for s, seeds in
               (("valid", (0,)), ("test", (0, 1, 2))) for k in seeds}
    loaded = {}
    while pending:
        changed = False
        for name in sorted(pending):
            path, target = evaluation/name, out/name
            if (target/"manifest.json").exists():
                verify_manifest(target)
                record = read(target/"record.json")
                assert record["audit_sha256"] == sha(__file__)
                assert record["evaluation_manifest_sha256"] == sha(path/"manifest.json")
                pending.remove(name)
                continue
            if not (evaluation/(name+".exit.json")).exists():
                continue
            assert read(evaluation/(name+".exit.json"))["exit_code"] == 0, name
            condition = read(path/"config.json")["condition"]
            if condition not in loaded:
                data = Prepared(prepared(condition))
                directory = ROOT/"data/strengths"/condition
                verify_manifest(directory)
                loaded[condition] = data, read(directory/"metadata.json")
            audit_job(path, target, *loaded[condition])
            pending.remove(name)
            changed = True
        if pending and not args.watch:
            break
        if pending and not changed:
            if (evaluation/"exit_code").exists():
                assert (evaluation/"exit_code").read_text().strip() == "0"
                raise RuntimeError("Finished evaluation has missing jobs: "+str(pending))
            time.sleep(10)
    write_json(out/"status.json", dict(pending=sorted(pending), completed=40-len(pending)))


if __name__ == "__main__":
    main()
