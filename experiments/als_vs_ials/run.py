"""Controlled confidence comparison and validation-only fold-in calibration."""
import argparse
import json
from pathlib import Path
import time
import numpy as np
from shared import (ROOT, VARIANTS, prepared, selection, factor_path, cohort,
                    search_cohort, initialize, increments, scores, stable_rank,
                    sources, sha, write_json, finish_manifest)
from matched import Prepared, Recorder
from kernel import root_state, greedy, mcts

CALIBRATED = ("A0", "paper_unit", "C3")
MULTIPLIERS = (.1, 1., 10., 100.)
ETAS = (0., .1, 1.)
STATIC = ("popularity", "item_norm") + tuple(
    f"fixed:{v}:full:{m}" for v in VARIANTS for m in ("dot", "cos"))


def verify_manifest(path):
    for name, digest in json.loads((path/"manifest.json").read_text()).items():
        assert sha(path/name) == digest, (path, name)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--condition", required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--selection", type=Path)
    parser.add_argument("--smoke-users", type=int)
    args = parser.parse_args()
    out = args.output
    out.mkdir(parents=True, exist_ok=False)
    data = Prepared(prepared(args.condition))
    choice = selection(args.condition)
    path = factor_path(args.condition, args.seed)
    fit = json.loads((path.parent/"config.json").read_text())
    manifest = json.loads((path.parent/"manifest.json").read_text())
    assert sha(path) == manifest[path.name]
    assert fit["input_manifest_sha256"] == sha(data.path/"manifest.json")
    assert fit["mf"]["seed"] == args.seed
    for key in ("factors", "alpha", "reg"):
        assert fit["mf"][key] == choice["mf"][key]
    if args.seed:
        assert fit["mf"]["max_epochs"] == choice["epoch"]
    else:
        assert sha(path) == choice["factor_sha256"]
    V = np.load(path).astype(np.float64)
    assert np.isfinite(V).all()
    gram = V.T@V
    alpha, lam = choice["mf"]["alpha"], choice["mf"]["reg"]
    strength_dir = ROOT/"data/strengths"/args.condition
    verify_manifest(strength_dir)
    strength_meta = json.loads((strength_dir/"metadata.json").read_text())
    assert strength_meta["input_manifest_sha256"] == sha(data.path/"manifest.json")
    strengths = {s: np.load(strength_dir/(s+"_strength.npy"), mmap_mode="r")
                 for s in ("history", "valid")}
    popularity = np.load(strength_dir/"popularity.npy")
    norms = np.linalg.norm(V, axis=1)
    stage = "test" if args.selection else "valid"
    users = cohort(data, stage)
    if args.smoke_users:
        users = users[:args.smoke_users]
    searched = search_cohort(users)
    cfg = dict(condition=args.condition, stage=stage, seed=args.seed, mf=choice,
               users=users.tolist(), search_users=sorted(searched), sources=sources(),
               factor_sha256=sha(path), input_manifest_sha256=sha(data.path/"manifest.json"),
               strength_manifest_sha256=sha(strength_dir/"manifest.json"),
               protocol_sha256=sha(ROOT/"research/als_vs_ials/PROTOCOL.md"),
               smoke=bool(args.smoke_users))
    selected = None
    if args.selection:
        verify_manifest(args.selection)
        previous = json.loads((args.selection/"config.json").read_text())
        assert previous["sources"] == cfg["sources"]
        assert previous["protocol_sha256"] == cfg["protocol_sha256"]
        assert previous["condition"] == args.condition and previous["seed"] == 0
        assert not previous["smoke"] or args.smoke_users
        selected = json.loads((args.selection/"selection.json").read_text())
        cfg["selection_sha256"] = sha(args.selection/"selection.json")
    write_json(out/"config.json", cfg)
    recorder = Recorder(out, stage)
    started = time.monotonic()
    coverage, diagnostics = [], []
    for j, user in enumerate(users):
        user = int(user)
        history, targets = data.root(user, stage)
        used = np.unique(history)
        pieces = []
        for split in (("history", "valid") if stage == "test" else ("history",)):
            offsets = data.arrays[split+"_offsets"]
            pieces.append(strengths[split][offsets[user]:offsets[user+1]])
        intensity = np.concatenate(pieces)/strength_meta["train_mean"]
        assert len(intensity) == len(history)
        ids = np.setdiff1d(data.arrays["pool"], used)
        # Same catalog convention as previous training and evaluation, including
        # zero-factor catalog items; no test-dependent item filtering.
        state_cache, score_cache, search_cache = {}, {}, {}

        def state_for(variant, multiplier=1.):
            canonical = "C3" if variant == "paper_unit" else variant
            if canonical == "C4" and strength_meta["constant"]:
                canonical = "C3"
            if canonical == "A0" and len(used) == len(history):
                canonical = "C0"
            key = canonical, multiplier
            if key not in state_cache:
                state_cache[key] = initialize(V, history, intensity, canonical,
                                               alpha, lam*multiplier, gram)
            return key, state_cache[key]

        def values_for(variant, multiplier=1.):
            key, state = state_for(variant, multiplier)
            delta, kappa = increments(variant, alpha)
            signature = key, delta, kappa
            if signature not in score_cache:
                score_cache[signature] = scores(V, ids, state, delta, kappa)
            return key, state, score_cache[signature]

        _, _, reference = values_for("C3")
        pool = np.unique(np.concatenate([
            stable_rank(ids, reference["dot"], 50),
            stable_rank(ids, reference["cos"], 50),
            stable_rank(ids, reference["post_cos"]+.1/(1+abs(reference["shift"])), 50)]))
        locations = np.searchsorted(ids, pool)
        assert np.array_equal(ids[locations], pool)
        pool_set, used_set, ids_set = set(pool), set(used), set(ids)

        def emit(name, ranking, elapsed=0., **extra):
            assert len(ranking) == len(set(ranking))
            assert not set(ranking)&used_set and set(ranking) <= ids_set
            if ":pool:" in name or name.startswith("pool_"):
                assert set(ranking) <= pool_set
            recorder.emit(user, name, ranking, targets, elapsed, **extra)

        for name, value in (("popularity", popularity[ids]), ("item_norm", norms[ids])):
            emit(name, stable_rank(ids, value, 10))
            if user in searched:
                emit("pool_"+name, stable_rank(pool, value[locations], 10),
                     search_pool=pool.tolist())

        def evaluate(track, variant, multiplier=1., eta=.1):
            key, state, val = values_for(variant, multiplier)
            penalty = 1/(1+abs(val["shift"]))
            methods = dict(dot=val["dot"], cos=val["cos"], plan1_dot=val["post_dot"],
                           plan1_cos=val["post_cos"], plan1=val["post_cos"]+eta*penalty)
            if variant == "paper_unit":
                methods["plan1_pre"] = val["cos"]+eta*penalty
            prefix = track+":"+variant
            for name, value in methods.items():
                emit(prefix+":full:"+name, stable_rank(ids, value, 10))
                if user in searched:
                    emit(prefix+":pool:"+name, stable_rank(pool, value[locations], 10),
                         search_pool=pool.tolist())
            if user not in searched:
                return
            delta, kappa = increments(variant, alpha)
            for timing in (("post", "pre") if variant == "paper_unit" else ("post",)):
                for family, function in (("greedy", greedy), ("mcts", mcts)):
                    signature = key, delta, kappa, eta, timing, family
                    if signature not in search_cache:
                        start = time.perf_counter()
                        root = root_state(V[pool], state.P, state.u)
                        ranking, diag = function(root, delta, kappa, eta=eta, timing=timing)
                        search_cache[signature] = (pool[ranking].tolist(), diag,
                                                   time.perf_counter()-start)
                    ranking, diag, elapsed = search_cache[signature]
                    name = family+("_pre" if timing == "pre" else "")
                    emit(prefix+":pool:"+name, ranking, elapsed,
                         tree=diag, search_pool=pool.tolist())

        for variant in VARIANTS:
            evaluate("fixed", variant)
        if selected is not None:
            for variant, setting in selected["calibration"].items():
                evaluate("cal", variant, setting["multiplier"], setting["eta"])
        else:
            for variant in CALIBRATED:
                for multiplier in MULTIPLIERS:
                    _, _, val = values_for(variant, multiplier)
                    for eta in ETAS:
                        value = val["post_cos"]+eta/(1+abs(val["shift"]))
                        name = f"grid:{variant}:m{multiplier:g}:e{eta:g}"
                        emit(name, stable_rank(ids, value, 10))
        available = targets&set(ids)
        coverage.append(dict(targets=len(targets), available=len(available),
                             seen=len(targets&used_set), search=len(targets&pool_set),
                             recall_ceiling=min(10, len(available))/len(targets),
                             in_search=user in searched))
        diagnostics.append(dict(history_events=len(history), history_distinct=len(used),
                                intensity_mean=float(np.mean(intensity)),
                                search_size=len(pool)))
        if (j+1) % 25 == 0 or args.smoke_users:
            status = dict(stage=stage, users_done=j+1, users_total=len(users),
                          elapsed_s=time.monotonic()-started)
            write_json(out/"status.json", status)
            print(status, flush=True)
    metrics = recorder.close()
    if selected is None:
        calibration = {}
        for variant in CALIBRATED:
            multiplier, eta = max(
                ((m, e) for m in MULTIPLIERS for e in ETAS),
                key=lambda pair: metrics[f"grid:{variant}:m{pair[0]:g}:e{pair[1]:g}"]["ndcg"])
            calibration[variant] = dict(multiplier=multiplier, eta=eta)
        pool_static = ("pool_popularity", "pool_item_norm") + tuple(
            n.replace(":full:", ":pool:") for n in STATIC if n.startswith("fixed:"))
        write_json(out/"selection.json", dict(
            calibration=calibration, best_static=max(STATIC, key=lambda n:metrics[n]["ndcg"]),
            best_pool_static=max(pool_static, key=lambda n:metrics[n]["ndcg"]),
            criterion="seed0 validation mean user nDCG; ties first smaller multiplier/eta"))
    total = sum(r["targets"] for r in coverage)
    subset = [r for r in coverage if r["in_search"]]
    write_json(out/"coverage.json", dict(
        n_users=len(users), n_search_users=len(searched), target_pairs=total,
        **{n+"_pair_fraction":sum(r[n] for r in coverage)/total for n in ("available", "seen")},
        search_target_pair_fraction=sum(r["search"] for r in subset)/sum(r["targets"] for r in subset),
        users_without_available_target=sum(r["available"] == 0 for r in coverage)/len(users),
        mean_recall_ceiling=float(np.mean([r["recall_ceiling"] for r in coverage])),
        **{n:float(np.mean([r[n] for r in diagnostics])) for n in diagnostics[0]}))
    write_json(out/"status.json", dict(stage="completed", elapsed_s=time.monotonic()-started))
    finish_manifest(out)


if __name__ == "__main__":
    main()
