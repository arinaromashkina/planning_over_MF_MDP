"""H13 E13-2 — cluster-level MF-MDP planning on the KuaiRec decision replay.

Design: docs/H13_LEVERAGE_RESTORATION_DESIGN.md sec. 3 (E13-2). The cluster MDP is
a TRUE MF-MDP over K "meta-items" (taste clusters): item factors V (frozen iALS)
-> k-means centroids G (K x d); the user state is the U0 fold-in over the user's
history mapped to cluster centroids (e5.ArmState with V := G); actions = clusters
(reusable); transition = paper fold-in of the centroid; reward = eq. (8) at the
cluster level; planner = cluster MCTS (src/mf_mdp/cluster/cluster_mcts.py).
Retrieval inside the chosen cluster is FIXED across arms: live items of the
cluster in root item-cos order (item-level root state, frozen) — so arms differ
ONLY in the cluster sequence they choose. Realized outcomes from the replay (E5).

Arms (paired users): item_greedy (= H11 Static reference), cluster_static (root
cluster ranking), cluster_greedy (updated state, no lookahead), cluster_plan1
(eq. 8), cluster_plank{50,200} (cluster MCTS; 300-user subset), pop_cluster
(train-positive counts), oracle (hindsight). Protocols: LLN (primary, 5 seeds) and
GTS (secondary, 2 seeds). K in {30, 50, 100} (d/K = 0.53/0.32/0.16).

Primary contrast (pre-registered): cluster_plank200 - cluster_static at K=50 LLN,
paired CI95 over users. Mechanism: cluster_greedy - cluster_static (state
dependence), cluster_plank200 - cluster_greedy (depth).

Run:  .venv/bin/python experiments/h13/run_cluster_mdp_replay.py --protocol lln --seed 0
Merge: .venv/bin/python experiments/h13/run_cluster_mdp_replay.py --protocol lln --merge
Output: outputs/h13/cluster_mdp_{protocol}_seed{k}.json -> cluster_mdp_{protocol}.json
"""

from __future__ import annotations

import argparse
import copy
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "h6"))

import run_kuairec_foldin as e5
from common import paired_bootstrap_ci
from mf_mdp.cluster import kmeans
from mf_mdp.cluster.cluster_mcts import ClusterMCTSConfig, cluster_mcts_best_action
from mf_mdp.data.kuairec import TAU_NEG, TAU_POS, load_small_matrix
from mf_mdp.mf import train_ials

H_EPISODE = e5.H_EPISODE
LLN_TAIL = 100
ETA = 1.0
SEEDS = (0, 1, 2, 3, 4)
GTS_SEEDS = (0, 1)
K_GRID = (30, 50, 100)
K_PRIMARY = 50
MCTS_NSIMS = (50, 100)  # Amendment 5: E13-1 established budget monotonicity;
MCTS_USERS = 300        # nsim=100 is the practical upper budget on shared vCPUs
MCTS_CFG = ClusterMCTSConfig(eta=ETA, gamma=0.9, c_uct=1.0, expansion_width=20,
                             horizon=8)
ARMS = ("item_greedy", "cluster_static", "cluster_greedy", "cluster_plan1",
        "pop_cluster", "oracle") + tuple(f"cluster_plank{n}" for n in MCTS_NSIMS)


def init_state(V, A_base, items, ys, t_last):
    st = e5.ArmState(V, e5.IALS_CFG, A_base, "U0", 0.0)
    st.init_batch(t_last, items, ys, np.zeros(len(items)))
    return st


def cluster_episode(arm, K, G, queues0, root_cl_cos, pop_order, st0, cand_y,
                    cand_wr, pos, H):
    """One H-step episode for a cluster-policy arm; returns (J, wr)."""
    queues = {c: list(q) for c, q in queues0.items()}
    st = copy.deepcopy(st0)
    gnorm = np.linalg.norm(G, axis=1)
    gnorm = np.where(gnorm == 0, 1.0, gnorm)
    rewards, wrs = [], []
    for _ in range(H):
        allowed = np.array([len(queues.get(c, ())) > 0 for c in range(K)])
        if not allowed.any():
            break
        if arm == "cluster_static":
            s = np.where(allowed, root_cl_cos, -np.inf)
            c = int(np.argmax(s))
        elif arm == "pop_cluster":
            c = next(cc for cc in pop_order if allowed[cc])
        elif arm == "cluster_greedy":
            u = st.u()
            un = np.linalg.norm(u)
            s = (G @ u) / (gnorm * un) if un > 0 else np.zeros(K)
            s[~allowed] = -np.inf
            c = int(np.argmax(s))
        elif arm == "cluster_plan1":
            u = st.u()
            un = np.linalg.norm(u)
            P = st.matrices()[2]
            Vc = G
            uTv = Vc @ u
            cos = uTv / (gnorm * max(un, 1e-300)) if un > 0 else np.zeros(K)
            Z = (P @ Vc.T).T
            tau = np.einsum("ij,ij->i", Vc, Z)
            ds = tau / (1.0 + tau) * (1.0 - uTv)
            s = cos + ETA / (1.0 + np.abs(ds))
            s[~allowed] = -np.inf
            c = int(np.argmax(s))
        elif arm.startswith("cluster_plank"):
            ns = int(arm[len("cluster_plank"):])
            cfg = ClusterMCTSConfig(eta=MCTS_CFG.eta, gamma=MCTS_CFG.gamma,
                                    c_uct=MCTS_CFG.c_uct,
                                    expansion_width=MCTS_CFG.expansion_width,
                                    n_simulations=ns, horizon=MCTS_CFG.horizon)
            c = cluster_mcts_best_action(G, st.matrices()[2], st.u(), allowed, cfg)
            if c < 0:
                break
        else:
            raise ValueError(arm)
        item = queues[c].pop(0)
        j = int(pos[item])
        y_obs, wr_obs = int(cand_y[j]), float(cand_wr[j])
        rewards.append(float(y_obs if y_obs >= 0 else 0))
        wrs.append(min(wr_obs, e5.WR_CLIP))
        if y_obs >= 0:
            st.observe(0.0, c, y_obs)
    if not rewards:
        return float("nan"), float("nan")
    return float(np.mean(rewards)), float(np.mean(wrs))


def run_seed(seed, users_data, n_items, protocol, args, mcts_users=MCTS_USERS):
    t0 = time.time()
    if protocol == "gts":
        t_day_all = np.concatenate([u[0] for u in users_data])
        t1, t2 = e5.split_windows(t_day_all)
        train_pairs = e5._train_pairs(users_data, t1)
        _, V = train_ials(train_pairs, len(users_data), n_items, e5.IALS_CFG, seed=seed)
        windows, eval_users = {}, []
        for ui, (t, it, y, wr) in enumerate(users_data):
            pre = t < t2
            te = t >= t2
            consumed_pre = np.zeros(n_items, dtype=bool)
            consumed_pre[it[pre]] = True
            windows[ui] = dict(hist=(t[pre], it[pre], y[pre], wr[pre]),
                               test=(it[te], t[te], y[te], wr[te], consumed_pre))
            eval_users.append(ui)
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
        eligible = sorted(prefix.keys())
        perm = np.random.default_rng(10_000 + seed).permutation(eligible)
        eval_users = sorted(perm[max(1, int(0.2 * len(perm))):].tolist())
        windows = {}
        for ui in eligible:
            consumed_pre = np.zeros(n_items, dtype=bool)
            consumed_pre[prefix[ui][1]] = True
            windows[ui] = dict(hist=prefix[ui], test=(*tail[ui], consumed_pre))

    vnorm = np.linalg.norm(V, axis=1)
    vnorm = np.where(vnorm == 0, 1.0, vnorm)
    A_base_item = e5.IALS_CFG.lam * np.eye(e5.IALS_CFG.dim) + V.T @ V
    # clustering per K (depends on V, hence on seed)
    clusters = {}
    for K in K_GRID:
        ic, G = kmeans(V, K, seed=seed)
        A_base_cl = e5.IALS_CFG.lam * np.eye(e5.IALS_CFG.dim) + G.T @ G
        clusters[K] = (ic, G, A_base_cl)
    # cluster train popularity (positive counts) per K
    cl_pop = {}
    for K in K_GRID:
        ic = clusters[K][0]
        cnt = np.zeros(K)
        np.add.at(cnt, ic[train_pairs[:, 1]], 1.0)
        cl_pop[K] = np.argsort(-cnt, kind="stable")

    per_user = {f"{arm}|K{K}": {"J": [], "wr": []} for K in K_GRID
                for arm in ARMS if arm not in ("item_greedy", "oracle")}
    per_user["item_greedy|K0"] = {"J": [], "wr": []}
    per_user["oracle|K0"] = {"J": [], "wr": []}
    mcts_set = set(eval_users[:mcts_users])
    for n, ui in enumerate(eval_users):
        w = windows[ui]
        t, it, y, wr = w["hist"]
        cand, cand_t, cand_y, cand_wr, consumed_pre = w["test"]
        pos = np.full(n_items, -1, dtype=np.int64)
        pos[cand] = np.arange(len(cand))
        live = np.zeros(n_items, dtype=bool)
        live[cand] = True
        live &= ~consumed_pre
        labeled = y >= 0
        # item-level root state and frozen root-cos retrieval order
        st_item = init_state(V, A_base_item, it[labeled], y[labeled],
                             t[-1] if len(t) else 0.0)
        u_root = st_item.u()
        un = np.linalg.norm(u_root)
        live_idx = np.flatnonzero(live)
        if un > 0 and len(live_idx):
            s_root = (V[live_idx] @ u_root) / (vnorm[live_idx] * un)
        else:
            s_root = np.zeros(len(live_idx))
        root_order = live_idx[np.argsort(-s_root, kind="stable")]
        # K-independent reference arms
        H = min(H_EPISODE, len(root_order))
        if H:
            jj = pos[root_order[:H]]
            J_ig = float(np.mean([cand_y[x] if cand_y[x] >= 0 else 0 for x in jj]))
            wr_ig = float(np.mean([min(cand_wr[x], e5.WR_CLIP) for x in jj]))
        else:
            J_ig, wr_ig = float("nan"), float("nan")
        per_user["item_greedy|K0"]["J"].append(J_ig)
        per_user["item_greedy|K0"]["wr"].append(wr_ig)
        obs = cand_y[cand_y >= 0]
        per_user["oracle|K0"]["J"].append(
            float(np.mean(np.sort(obs)[-H_EPISODE:])) if len(obs) else float("nan"))
        per_user["oracle|K0"]["wr"].append(float("nan"))
        # cluster arms per K
        for K in K_GRID:
            ic, G, A_base_cl = clusters[K]
            gnorm = np.linalg.norm(G, axis=1)
            gnorm = np.where(gnorm == 0, 1.0, gnorm)
            queues0 = {}
            for c in range(K):
                items_c = [i for i in root_order if ic[i] == c]
                if items_c:
                    queues0[c] = items_c
            # root cluster cos from the cluster-level root state (built once per
            # (user, K); arms deepcopy it — init_batch is the expensive part)
            hist_cl = ic[it[labeled]]
            st0 = init_state(G, A_base_cl, hist_cl, y[labeled], 0.0)
            u_c = st0.u()
            unc = np.linalg.norm(u_c)
            root_cl_cos = (G @ u_c) / (gnorm * unc) if unc > 0 else np.zeros(K)
            for arm in ARMS:
                if arm in ("item_greedy", "oracle"):
                    continue
                if arm.startswith("cluster_plank") and ui not in mcts_set:
                    J, wr_ = float("nan"), float("nan")
                else:
                    J, wr_ = cluster_episode(arm, K, G, queues0, root_cl_cos,
                                             cl_pop[K], st0, cand_y, cand_wr,
                                             pos, H_EPISODE)
                per_user[f"{arm}|K{K}"]["J"].append(J)
                per_user[f"{arm}|K{K}"]["wr"].append(wr_)
        if (n + 1) % 200 == 0:
            print(f"  seed {seed}: {n + 1}/{len(eval_users)} users "
                  f"({time.time()-t0:.0f}s)", flush=True)

    out = {"seed": seed, "protocol": protocol, "eval_users": eval_users,
           "mcts_users": len(mcts_set), "per_user": per_user,
           "runtime_s": time.time() - t0}
    print(f"  seed {seed} done ({time.time()-t0:.0f}s)", flush=True)
    return out


def merge(per_seed, protocol):
    common_users = sorted(set.intersection(*[set(ps["eval_users"]) for ps in per_seed]))
    uidx = {u: i for i, u in enumerate(common_users)}
    arms = list(per_seed[0]["per_user"].keys())
    J = {}
    for a in arms:
        M = np.full((len(per_seed), len(common_users)), np.nan)
        for si, ps in enumerate(per_seed):
            for u, j in zip(ps["eval_users"], ps["per_user"][a]["J"]):
                i = uidx.get(u)
                if i is not None:
                    M[si, i] = j
        J[a] = M
    out = {"protocol": protocol, "seeds": [ps["seed"] for ps in per_seed],
           "n_common_users": len(common_users), "arms": {}}
    for a in arms:
        out["arms"][a] = {"J_mean": float(np.nanmean(J[a]))}
    # pre-registered contrasts
    contrasts = []
    for K in K_GRID:
        contrasts.append((f"cluster_greedy|K{K}", f"cluster_static|K{K}"))
        contrasts.append((f"cluster_static|K{K}", "item_greedy|K0"))
        contrasts.append((f"cluster_greedy|K{K}", "item_greedy|K0"))
        contrasts.append((f"cluster_plan1|K{K}", f"cluster_greedy|K{K}"))
        contrasts.append((f"pop_cluster|K{K}", f"cluster_static|K{K}"))
        for ns in MCTS_NSIMS:
            contrasts.append((f"cluster_plank{ns}|K{K}", f"cluster_static|K{K}"))
            contrasts.append((f"cluster_plank{ns}|K{K}", f"cluster_greedy|K{K}"))
    for a, b in contrasts:
        if a not in J or b not in J:
            continue
        Dm = np.nanmean(J[a] - J[b], axis=0)
        Dm = Dm[~np.isnan(Dm)]
        out["arms"][a][f"delta_vs_{b}"] = float(Dm.mean())
        out["arms"][a][f"delta_vs_{b}_ci95"] = paired_bootstrap_ci(Dm)
        out["arms"][a][f"delta_vs_{b}_n"] = int(len(Dm))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--protocol", choices=["gts", "lln"], required=True)
    ap.add_argument("--seed", type=int, default=-1)
    ap.add_argument("--seeds", type=int, default=len(SEEDS))
    ap.add_argument("--users", type=int, default=0)
    ap.add_argument("--mcts-users", type=int, default=MCTS_USERS)
    ap.add_argument("--tau-pos", type=float, default=TAU_POS)
    ap.add_argument("--tau-neg", type=float, default=TAU_NEG)
    ap.add_argument("--merge", action="store_true")
    ap.add_argument("--tag", default="")
    args = ap.parse_args()
    t0 = time.time()
    out_dir = Path(os.environ.get("MFMDP_OUTPUT_ROOT", "./outputs")) / "h13"
    out_dir.mkdir(parents=True, exist_ok=True)
    tag = f"_{args.tag}" if args.tag else ""
    seeds = GTS_SEEDS if args.protocol == "gts" else SEEDS

    if args.merge:
        per_seed = []
        for s in seeds[:args.seeds]:
            p = out_dir / f"cluster_mdp_{args.protocol}_seed{s}{tag}.json"
            per_seed.append(json.loads(p.read_text()))
        merged = merge(per_seed, args.protocol)
        merged["config"] = {"protocol": args.protocol, "H": H_EPISODE, "eta": ETA,
                            "K_grid": K_GRID, "K_primary": K_PRIMARY,
                            "mcts_nsims": MCTS_NSIMS, "mcts_users": MCTS_USERS}
        path = out_dir / f"cluster_mdp_{args.protocol}{tag}.json"
        path.write_text(json.dumps(merged))
        print(f"-> {path}")
        for K in K_GRID:
            for arm in ARMS:
                a = f"{arm}|K{K}"
                if a not in merged["arms"]:
                    continue
                v = merged["arms"][a]
                line = f"  {a:26s} J={v['J_mean']:.4f}"
                for kk in v:
                    if kk.startswith("delta_vs_") and not kk.endswith(("_ci95", "_n")):
                        ci = v[kk + "_ci95"]
                        line += f" | {kk[9:]}: {v[kk]:+.4f} [{ci[0]:+.4f},{ci[1]:+.4f}]"
                print(line)
        return

    m = e5.dedup_first(load_small_matrix())
    y = m.labels(args.tau_pos, args.tau_neg)
    users_data = e5.build_user_events(m, y)
    if args.users:
        rng = np.random.default_rng(0)
        keep = np.sort(rng.choice(len(users_data), args.users, replace=False))
        users_data = [users_data[i] for i in keep]
        print(f"subsample: {len(users_data)} users", flush=True)

    seed_list = [args.seed] if args.seed >= 0 else list(seeds)
    for s in seed_list:
        res = run_seed(s, users_data, m.n_videos, args.protocol, args,
                       mcts_users=args.mcts_users)
        res["git"] = _git_info()
        path = out_dir / f"cluster_mdp_{args.protocol}_seed{s}{tag}.json"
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
