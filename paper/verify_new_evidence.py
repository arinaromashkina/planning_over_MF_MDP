"""Recompute v3 evidence from immutable snapshots and downloaded saved outputs.

No training or remote job is launched. The input directory is git-ignored.
Run from the repository root: .venv/bin/python paper/verify_new_evidence.py
"""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
INPUT = ROOT / "outputs/article_v3"
OUT = ROOT / "paper/evidence"


def read(path):
    return json.loads(path.read_text())


def ci(diff):
    rng = np.random.default_rng(0)
    draws = [rng.choice(diff, len(diff), replace=True).mean() for _ in range(2000)]
    return np.quantile(draws, [.025, .975]).tolist()


def main():
    OUT.mkdir(exist_ok=True)
    cluster = []
    for protocol in ("lln", "gts"):
        runs = [read(p) for p in sorted((INPUT / "remote/h13").glob(f"cluster_mdp_{protocol}_seed*.json"))]
        assert len(runs) == (5 if protocol == "lln" else 2)
        common = sorted(set.intersection(*(set(r["eval_users"]) for r in runs)))
        arrays = {}
        for arm in runs[0]["per_user"]:
            arrays[arm] = np.asarray([[r["per_user"][arm]["J"][r["eval_users"].index(u)]
                                       for u in common] for r in runs])
        for k in (30, 50, 100):
            treatment = arrays[f"cluster_plank100|K{k}"]
            mask = np.isfinite(treatment)
            counts = mask.sum(axis=0)
            keep = counts > 0
            names = [f"cluster_static|K{k}", f"cluster_greedy|K{k}",
                     f"pop_cluster|K{k}", "item_greedy|K0"]
            row = {"protocol": protocol, "K": k, "n_users": int(keep.sum()),
                   "n_seed_user_pairs": int(mask.sum()), "n_seeds": len(runs),
                   "means": {}, "contrasts": {}}
            for name in [f"cluster_plank100|K{k}", *names]:
                # Average the observed seed values within each user, then users.
                means = np.where(mask, arrays[name], 0).sum(axis=0)[keep] / counts[keep]
                row["means"][name] = float(means.mean())
            for name in names:
                differences = np.where(mask, treatment - arrays[name], 0).sum(axis=0)[keep] / counts[keep]
                row["contrasts"][name] = {"mean": float(differences.mean()), "ci95": ci(differences)}
                assert np.isclose(row["means"][f"cluster_plank100|K{k}"] - row["means"][name], differences.mean())
            cluster.append(row)
    (OUT / "cluster_verified.json").write_text(json.dumps(cluster, indent=2) + "\n")

    sweep = []
    for p in sorted((INPUT / "remote/h13").glob("leverage_sweep_cell_*.json")):
        result = read(p)
        assert len(result["cells"]) == 6 and result["config"]["n_users"] == 100
        for name, old in result["by_cell"].items():
            diff = np.asarray([c["delta_plank100_vs_greedy"] for c in result["cells"]])
            assert np.isclose(diff.mean(), old["delta_plank100_vs_greedy"])
            assert np.allclose(ci(diff), old["delta_plank100_vs_greedy_ci95"])
            # Two-sided Student t critical value, df=5 (six independent seeds).
            half = 2.570581835636305*diff.std(ddof=1)/np.sqrt(len(diff))
            sweep.append({"cell": name, "N": result["cells"][0]["n_items"],
                          "regime": result["cells"][0]["regime"], "d_over_N": old["d_over_n"],
                          "mean_leverage": old["tau_root_mean"], "mean": float(diff.mean()),
                          "ci95_seed_bootstrap": ci(diff),
                          "ci95_seed_t": [float(diff.mean()-half), float(diff.mean()+half)],
                          "seed_differences": diff.tolist()})
    assert len(sweep) == 10
    (OUT / "leverage_verified.json").write_text(json.dumps(sweep, indent=2) + "\n")

    snapshot = INPUT / "evidence/h14"
    sys.path.insert(0, str(snapshot / "src"))
    from mf_mdp.envs.env_f import EnvF, EnvFConfig
    from mf_mdp.h14.reps import Rep
    from mf_mdp.h14.world import attach_heads, FeatureMap
    from mf_mdp.h14.evaluate import init_worker_wm, WORKER
    cfg = EnvFConfig(n_items=60, n_categories=6, dim=8)
    env = EnvF(cfg)
    rng = np.random.default_rng(77)
    learned = rng.normal(size=(60, 8))*.2
    rep = Rep("mf", n_categories=6)
    fmap = FeatureMap(rep, 8, env.q)
    heads = {"resp_w": rng.normal(size=fmap.size), "resp_b": .1,
             "rew_w": rng.normal(size=fmap.size), "rew_b": .2,
             "haz_w": rng.normal(size=fmap.size), "haz_b": -.1}
    wm = attach_heads(rep, learned, env.q, env.cat, heads, 1.13)
    base = learned.T @ learned + np.eye(8)
    empty = np.array([], dtype=int)
    state = rep.init_state(empty, empty, empty, empty, learned, base)
    before = np.max(np.abs(wm.p_catalog(state)-wm.p_items(state, np.arange(60))))
    init_worker_wm(vars(cfg), "greedy", {}, wm, base)
    worker = WORKER["wm"]
    after = np.max(np.abs(worker.p_catalog(state)-worker.p_items(state, np.arange(60))))
    assert before < 1e-6 and after > .01
    assert np.allclose(worker.E, env.V) and np.allclose(worker.fmap.E32, learned)
    # One real day is already expressed in days by main(); collect_events divides
    # it by DAY_S once more, then clamps the result to 0.001.
    day_as_run = max(1.0 / 86400.0, .001)
    audit = {"snapshot": "3d11423", "catalog_vs_item_probability_max_error_before_worker": float(before),
             "catalog_vs_item_probability_max_error_after_worker": float(after),
             "one_day_gap_as_run_days": day_as_run,
             "h14_status": "excluded from confirmatory conclusions; requires corrected rerun"}
    (OUT / "h14_audit.json").write_text(json.dumps(audit, indent=2) + "\n")
    manifest = []
    for p in sorted((INPUT / "remote").glob("*/*.json")):
        manifest.append({"path": str(p.relative_to(ROOT)), "bytes": p.stat().st_size,
                         "sha256": hashlib.sha256(p.read_bytes()).hexdigest()})
    (OUT / "input_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps({"cluster_cells_verified": len(cluster), "leverage_cells_verified": len(sweep),
                      "raw_inputs_hashed": len(manifest), "h14_audit": audit}, indent=2))


if __name__ == "__main__":
    main()
