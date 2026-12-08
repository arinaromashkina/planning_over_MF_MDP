"""H12 E12-A/B — pool composition vs search budget on the KuaiRec decision replay.

Design: docs/H12_POOL_VS_SEARCH_BUDGET_DESIGN.md (pre-registered 2026-12-06).
Replay engine and protocol windows mirror H11 (`experiments/h11/
run_kuairec_alignment.py`); update rule = U0. Pools are computed ONCE per user at
the episode root from prefix information only (static pools, H3-consistent;
sequential pool refresh is out of scope, design sec. 3) and intersected with the
live candidate mask at every step.

Pools: full (= live), sasrec@M, mf@M (top-M root cosine), union@M (mf ∪ sasrec),
pop@M (top-M train log-pop), rand@M (seeded random live; exploration control).
Readouts: greedy, Plan-1 (eq. 8), Plan-K (masked MCTS, nsim in {25, 100}) on a
400-user subsample. Every pick is wall-clocked for the E12-B frontier
(J vs seconds-per-pick).

Run:  .venv/bin/python experiments/h12/run_pool_budget.py --protocol lln --seed 0
Merge: .venv/bin/python experiments/h12/run_pool_budget.py --protocol lln --merge
Output: outputs/h12/pool_budget_{protocol}_seed{k}.json -> pool_budget_{protocol}.json
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "h6"))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "h11"))

import run_kuairec_foldin as e5
from common import paired_bootstrap_ci
from mf_mdp.alignment import MaskedMCTSConfig, internal_features, masked_mcts_best_action
from mf_mdp.data.kuairec import TAU_NEG, TAU_POS, load_small_matrix
from mf_mdp.mdp import MFState
from mf_mdp.mf import train_ials

H_EPISODE = e5.H_EPISODE
LLN_TAIL = 100
ETA = 1.0
SEEDS = (0, 1, 2, 3, 4)
GTS_SEEDS = (0, 1)  # design sec. 5: GTS is the secondary protocol
M_LLN = (10, 25, 50)  # Amendment 2: M must be < LLN tail (100) to restrict
M_GTS = (50, 100, 200)
MCTS_NSIMS = (25, 100)
MCTS_POOLS = ("full", "sasrec@50", "mf@50")  # Amendment 2 (compute budget)
PLANK_USERS = 150  # Amendment 2
MCTS_BASE = MaskedMCTSConfig(eta=ETA, gamma=0.9, c_uct=1.0, expansion_width=20,
                             n_simulations=100, horizon=10)

# (pool_name, M) x readout arms; full = no pool restriction
POP_RAND_M = {"lln": 50, "gts": 100}  # pool size for the pop/rand controls


def arm_matrix(protocol):
    Ms = M_LLN if protocol == "lln" else M_GTS
    mpr = POP_RAND_M[protocol]
    arms = {}
    pool_specs = [("full", 0)] + [(f"sasrec@{M}", M) for M in Ms] \
        + [(f"mf@{M}", M) for M in Ms] + [(f"union@{M}", M) for M in Ms] \
        + [(f"pop@{mpr}", mpr), (f"rand@{mpr}", mpr)]
    for ps, _ in pool_specs:
        arms[f"greedy|{ps}"] = ("greedy", ps)
    for ps in ("full", f"sasrec@{Ms[-1]}", f"union@{Ms[-1]}"):
        arms[f"plan1|{ps}"] = ("plan1", ps)
    for ns in MCTS_NSIMS:
        for ps in MCTS_POOLS:
            arms[f"plank{ns}|{ps}"] = (f"plank{ns}", ps)
    return arms


def build_pools(u_root, V, vnorm, log_pop, live, sasrec_rank, M_list, rng,
                pop_rand_m=100):
    """Pool boolean masks over the catalog, from root information only."""
    pools = {"full": live.copy()}
    live_idx = np.flatnonzero(live)
    un = np.linalg.norm(u_root)
    if un > 0:
        s = (V[live_idx] @ u_root) / (vnorm[live_idx] * un)
    else:
        s = np.zeros(len(live_idx))
    mf_order = live_idx[np.argsort(-s, kind="stable")]
    sr_order = np.array([i for i in sasrec_rank if live[i]], dtype=np.int64)
    pop_order = live_idx[np.argsort(-log_pop[live_idx], kind="stable")]
    for M in M_list:
        mf_set = mf_order[:M]
        sr_set = sr_order[:M]
        pools[f"mf@{M}"] = np.isin(np.arange(len(V)), mf_set)
        pools[f"sasrec@{M}"] = np.isin(np.arange(len(V)), sr_set)
        pools[f"union@{M}"] = pools[f"mf@{M}"] | pools[f"sasrec@{M}"]
    pools[f"pop@{pop_rand_m}"] = np.isin(np.arange(len(V)),
                                         pop_order[:pop_rand_m])
    take = min(pop_rand_m, len(live_idx))
    pools[f"rand@{pop_rand_m}"] = np.isin(
        np.arange(len(V)), rng.choice(live_idx, take, replace=False))
    return pools


def pool_episode(st, V, vnorm, log_pop, consumed_pre, cand, cand_t, cand_y, cand_wr,
                 H, readout, pool_mask):
    """One H-step episode restricted to pool_mask ∩ live; returns (J, wr, sec/pick)."""
    n_items = len(V)
    pos = np.full(n_items, -1, dtype=np.int64)
    pos[cand] = np.arange(len(cand))
    avail = np.zeros(n_items, dtype=bool)
    avail[cand] = True
    avail &= ~consumed_pre
    avail &= pool_mask
    rewards, wrs = [], []
    t_picks = 0.0
    for _ in range(H):
        live = np.flatnonzero(avail)
        if len(live) == 0:
            break
        t0 = time.perf_counter()
        if readout.startswith("plank"):
            ns = int(readout[5:])
            cfg = MaskedMCTSConfig(eta=MCTS_BASE.eta, gamma=MCTS_BASE.gamma,
                                   c_uct=MCTS_BASE.c_uct,
                                   expansion_width=MCTS_BASE.expansion_width,
                                   n_simulations=ns, horizon=MCTS_BASE.horizon)
            a = masked_mcts_best_action(V, MFState(P=st.matrices()[2], u=st.u(),
                                                   consumed=()), avail, cfg)
            if a < 0:
                break
        else:
            u = st.u()
            if readout == "greedy":
                un = np.linalg.norm(u)
                s = (V[live] @ u) / (vnorm[live] * un) if un > 0 \
                    else np.zeros(len(live))
            elif readout == "plan1":
                F = internal_features(st, V, vnorm, log_pop, live, ETA)
                s = F[:, 0] + ETA * F[:, 3]
            else:
                raise ValueError(readout)
            a = int(live[int(np.argmax(s))])
        t_picks += time.perf_counter() - t0
        j = int(pos[a])
        y_obs, wr_obs = int(cand_y[j]), float(cand_wr[j])
        rewards.append(float(y_obs if y_obs >= 0 else 0))
        wrs.append(min(wr_obs, e5.WR_CLIP))
        avail[a] = False
        if y_obs >= 0:
            st.observe(cand_t[j], a, y_obs)
    if not rewards:
        return float("nan"), float("nan"), t_picks, 0
    return float(np.mean(rewards)), float(np.mean(wrs)), t_picks, len(rewards)


def run_seed(seed, users_data, n_items, protocol, logits, args):
    t0 = time.time()
    rng = np.random.default_rng(700 + seed)

    if protocol == "gts":
        t_day_all = np.concatenate([u[0] for u in users_data])
        t1, t2 = e5.split_windows(t_day_all)
        train_pairs = e5._train_pairs(users_data, t1)
        _, V = train_ials(train_pairs, len(users_data), n_items, e5.IALS_CFG, seed=seed)
        vnorm = np.linalg.norm(V, axis=1)
        vnorm = np.where(vnorm == 0, 1.0, vnorm)
        A_base = e5.IALS_CFG.lam * np.eye(e5.IALS_CFG.dim) + V.T @ V
        log_pop = np.log1p(np.bincount(train_pairs[:, 1],
                                       minlength=n_items).astype(float))
        windows, eval_users = {}, []
        for ui, (t, it, y, wr) in enumerate(users_data):
            pre = t < t2
            te = t >= t2
            consumed_pre = np.zeros(n_items, dtype=bool)
            consumed_pre[it[pre]] = True
            windows[ui] = dict(hist_pretest=(t[pre], it[pre], y[pre], wr[pre]),
                               test=(it[te], t[te], y[te], wr[te], consumed_pre))
            eval_users.append(ui)
        M_list = M_GTS
    else:
        prefix, tail = {}, {}
        for ui, (t, it, y, wr) in enumerate(users_data):
            if len(t) < LLN_TAIL + 5:
                continue
            prefix[ui] = (t[:-LLN_TAIL], it[:-LLN_TAIL], y[:-LLN_TAIL],
                          wr[:-LLN_TAIL])
            tail[ui] = (it[-LLN_TAIL:], t[-LLN_TAIL:], y[-LLN_TAIL:],
                        wr[-LLN_TAIL:])
        us, its = [], []
        for ui, (t, it, y, wr) in prefix.items():
            m1 = y == 1
            us.append(np.full(int(m1.sum()), ui, dtype=np.int64))
            its.append(it[m1])
        train_pairs = np.stack([np.concatenate(us), np.concatenate(its)], axis=1)
        _, V = train_ials(train_pairs, len(users_data), n_items, e5.IALS_CFG, seed=seed)
        vnorm = np.linalg.norm(V, axis=1)
        vnorm = np.where(vnorm == 0, 1.0, vnorm)
        A_base = e5.IALS_CFG.lam * np.eye(e5.IALS_CFG.dim) + V.T @ V
        log_pop = np.log1p(np.bincount(train_pairs[:, 1],
                                       minlength=n_items).astype(float))
        eligible = sorted(prefix.keys())
        perm = np.random.default_rng(10_000 + seed).permutation(eligible)
        eval_users = sorted(perm[max(1, int(0.2 * len(perm))):].tolist())
        windows = {}
        for ui in eligible:
            consumed_pre = np.zeros(n_items, dtype=bool)
            consumed_pre[prefix[ui][1]] = True
            windows[ui] = dict(hist_pretest=prefix[ui],
                               test=(*tail[ui], consumed_pre))
        M_list = M_LLN

    arms = arm_matrix(protocol)
    per_user = {a: {"J": [], "wr": [], "sec": [], "picks": []} for a in arms}
    coverage = {f"sasrec@{M}": [] for M in M_list}
    coverage.update({f"mf@{M}": [] for M in M_list})
    plank_set = set(eval_users[:args.plank_users])
    for n, ui in enumerate(eval_users):
        w = windows[ui]
        hist = w["hist_pretest"]
        cand, cand_t, cand_y, cand_wr, consumed_pre = w["test"]
        # root state + pools (prefix information only)
        st_root = e5.ArmState(V, e5.IALS_CFG, A_base, "U0", 0.0)
        t, it, y, wr = hist
        labeled = y >= 0
        st_root.init_batch(t[-1] if len(t) else 0.0, it[labeled], y[labeled],
                           t[labeled])
        live_root = np.zeros(n_items, dtype=bool)
        live_root[cand] = True
        live_root &= ~consumed_pre
        sasrec_rank = np.argsort(-logits[ui], kind="stable")
        pools = build_pools(st_root.u(), V, vnorm, log_pop, live_root, sasrec_rank,
                            M_list, np.random.default_rng(9000 + seed * 100003 + ui),
                            pop_rand_m=POP_RAND_M[protocol])
        # pool coverage of realized test positives (H3-a analog)
        test_pos = set(cand[cand_y == 1].tolist())
        for M in M_list:
            for pname in (f"sasrec@{M}", f"mf@{M}"):
                pset = set(np.flatnonzero(pools[pname]).tolist())
                coverage[pname].append(
                    len(pset & test_pos) / len(test_pos) if test_pos else np.nan)
        for arm, (readout, ps) in arms.items():
            if readout.startswith("plank") and ui not in plank_set:
                per_user[arm]["J"].append(float("nan"))
                per_user[arm]["wr"].append(float("nan"))
                per_user[arm]["sec"].append(float("nan"))
                per_user[arm]["picks"].append(0)
                continue
            st = e5.ArmState(V, e5.IALS_CFG, A_base, "U0", 0.0)
            t, it, y, wr = hist
            labeled = y >= 0
            st.init_batch(t[-1] if len(t) else 0.0, it[labeled], y[labeled],
                          t[labeled])
            J, wr_, sec, picks = pool_episode(st, V, vnorm, log_pop, consumed_pre,
                                              cand, cand_t, cand_y, cand_wr,
                                              H_EPISODE, readout, pools[ps])
            per_user[arm]["J"].append(J)
            per_user[arm]["wr"].append(wr_)
            per_user[arm]["sec"].append(sec)
            per_user[arm]["picks"].append(picks)
        if (n + 1) % 200 == 0:
            print(f"  seed {seed}: {n + 1}/{len(eval_users)} users "
                  f"({time.time()-t0:.0f}s)", flush=True)

    out = {"seed": seed, "protocol": protocol, "eval_users": eval_users,
           "per_user": per_user,
           "coverage": {k: float(np.nanmean(v)) for k, v in coverage.items()},
           "runtime_s": time.time() - t0}
    print(f"  seed {seed} done ({time.time()-t0:.0f}s)", flush=True)
    return out


def merge(per_seed, protocol):
    common_users = sorted(set.intersection(*[set(ps["eval_users"]) for ps in per_seed]))
    uidx = {u: i for i, u in enumerate(common_users)}
    arms = list(per_seed[0]["per_user"].keys())
    J = {}
    SEC = {}
    for a in arms:
        M = np.full((len(per_seed), len(common_users)), np.nan)
        S = np.full((len(per_seed), len(common_users)), np.nan)
        for si, ps in enumerate(per_seed):
            for u, j, sec, pk in zip(ps["eval_users"], ps["per_user"][a]["J"],
                                     ps["per_user"][a]["sec"],
                                     ps["per_user"][a]["picks"]):
                i = uidx.get(u)
                if i is not None and pk:
                    M[si, i] = j
                    S[si, i] = sec / pk
        J[a], SEC[a] = M, S
    out = {"protocol": protocol, "seeds": [ps["seed"] for ps in per_seed],
           "n_common_users": len(common_users), "arms": {}}
    for a in arms:
        out["arms"][a] = {"J_mean": float(np.nanmean(J[a])),
                          "sec_per_pick": float(np.nanmean(SEC[a]))}
    # primary contrasts (design sec. 3): pool effect, search effect, complementarity
    contrasts = []
    Ms = M_LLN if protocol == "lln" else M_GTS
    mpr = POP_RAND_M[protocol]
    for M in Ms:
        contrasts.append((f"greedy|sasrec@{M}", "greedy|full"))
        contrasts.append((f"greedy|mf@{M}", "greedy|full"))
    contrasts.append((f"greedy|pop@{mpr}", "greedy|full"))
    contrasts.append((f"greedy|rand@{mpr}", "greedy|full"))
    contrasts.append((f"plan1|sasrec@{Ms[-1]}", f"greedy|sasrec@{Ms[-1]}"))
    for ns in MCTS_NSIMS:
        for ps in MCTS_POOLS:
            contrasts.append((f"plank{ns}|{ps}", f"greedy|{ps}"))
    for a, b in contrasts:
        if a not in J or b not in J:
            continue
        Dm = np.nanmean(J[a] - J[b], axis=0)
        Dm = Dm[~np.isnan(Dm)]
        out["arms"][a][f"delta_vs_{b}"] = float(Dm.mean())
        out["arms"][a][f"delta_vs_{b}_ci95"] = paired_bootstrap_ci(Dm)
        out["arms"][a][f"delta_vs_{b}_n"] = int(len(Dm))
    # complementarity: union vs best single pool at matched M
    for M in Ms:
        need = (f"greedy|mf@{M}", f"greedy|sasrec@{M}", f"greedy|union@{M}")
        if any(a not in J for a in need):
            continue
        best_single = np.nanmax(np.stack([J[f"greedy|mf@{M}"], J[f"greedy|sasrec@{M}"]]),
                                axis=0)
        Dm = np.nanmean(J[f"greedy|union@{M}"] - best_single, axis=0)
        Dm = Dm[~np.isnan(Dm)]
        out.setdefault("complementarity", {})[f"union@{M}_vs_best_single"] = {
            "delta": float(Dm.mean()), "ci95": paired_bootstrap_ci(Dm),
            "n": int(len(Dm))}
    # frontier: arms sorted by sec_per_pick
    out["frontier"] = sorted(
        [{"arm": a, "J": out["arms"][a]["J_mean"],
          "sec_per_pick": out["arms"][a]["sec_per_pick"]} for a in arms],
        key=lambda r: r["sec_per_pick"])
    out["coverage"] = {k: float(np.nanmean([ps["coverage"][k] for ps in per_seed]))
                       for k in per_seed[0]["coverage"]}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--protocol", choices=["gts", "lln"], required=True)
    ap.add_argument("--seed", type=int, default=-1)
    ap.add_argument("--seeds", type=int, default=len(SEEDS))
    ap.add_argument("--users", type=int, default=0)
    ap.add_argument("--tau-pos", type=float, default=TAU_POS)
    ap.add_argument("--tau-neg", type=float, default=TAU_NEG)
    ap.add_argument("--plank-users", type=int, default=PLANK_USERS)
    ap.add_argument("--merge", action="store_true")
    ap.add_argument("--tag", default="")
    args = ap.parse_args()
    t0 = time.time()

    out_dir = Path(os.environ.get("MFMDP_OUTPUT_ROOT", "./outputs")) / "h12"
    out_dir.mkdir(parents=True, exist_ok=True)
    tag = f"_{args.tag}" if args.tag else ""
    seeds = GTS_SEEDS if args.protocol == "gts" else SEEDS

    if args.merge:
        per_seed = []
        for s in seeds[:args.seeds]:
            p = out_dir / f"pool_budget_{args.protocol}_seed{s}{tag}.json"
            per_seed.append(json.loads(p.read_text()))
        merged = merge(per_seed, args.protocol)
        merged["config"] = {"protocol": args.protocol, "H": H_EPISODE, "eta": ETA,
                            "mcts_nsims": MCTS_NSIMS, "plank_users": PLANK_USERS,
                            "M": M_LLN if args.protocol == "lln" else M_GTS}
        path = out_dir / f"pool_budget_{args.protocol}{tag}.json"
        path.write_text(json.dumps(merged))
        print(f"-> {path}")
        for r in merged["frontier"]:
            print(f"  {r['arm']:28s} J={r['J']:.4f}  {r['sec_per_pick']*1000:7.2f} ms/pick")
        return

    m = e5.dedup_first(load_small_matrix())
    y = m.labels(args.tau_pos, args.tau_neg)
    users_data = e5.build_user_events(m, y)
    npz = np.load(out_dir / f"sasrec_kuairec_{args.protocol}.npz")
    logits = npz["logits"]
    if args.users:
        rng = np.random.default_rng(0)
        keep = np.sort(rng.choice(len(users_data), args.users, replace=False))
        users_data = [users_data[i] for i in keep]
        logits = logits[keep]  # smoke: reindex pools to the subsample
        print(f"subsample: {len(users_data)} users", flush=True)
    else:
        assert logits.shape[0] == len(users_data), \
            "logits rows must match users_data (train on the same user set)"

    seed_list = [args.seed] if args.seed >= 0 else list(seeds)
    for s in seed_list:
        res = run_seed(s, users_data, m.n_videos, args.protocol, logits, args)
        res["git"] = _git_info()
        path = out_dir / f"pool_budget_{args.protocol}_seed{s}{tag}.json"
        path.write_text(json.dumps(res))
        print(f"-> {path} ({time.time()-t0:.0f}s total)", flush=True)


def _git_info():
    try:
        root = Path(__file__).resolve().parent.parent.parent
        return {"commit": subprocess.check_output(["git", "rev-parse", "--short", "HEAD"],
                                                  cwd=root).decode().strip(),
                "branch": subprocess.check_output(["git", "rev-parse", "--abbrev-ref",
                                                   "HEAD"], cwd=root).decode().strip()}
    except Exception:
        return None


if __name__ == "__main__":
    main()
