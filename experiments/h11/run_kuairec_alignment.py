"""H11 E11-A — value alignment of the MF-MDP planner on KuaiRec (fully observed).

Pre-registered design: docs/H11_VALUE_ALIGNMENT_DESIGN.md (workspace root, 2026-12-05).
Builds on the E5 replay engine (experiments/h6/run_kuairec_foldin.py — data, ArmState,
windowing); update rule fixed to U0 (positive-only fold-in, the paper's rule — E5
showed update rules add nothing on real data, so H11 varies the VALUE/readout only).

Two protocols:
- GTS (--protocol gts): the E5 global time split (train 60% / val 20% / test 20%).
  Calibration (aligned ranker) is fit on VALIDATION-window outcomes only; arms are
  evaluated on the test window. H=20.
- LLN (--protocol lln): per-user leave-last-100 (Amendment 1: with tail = H the
  episode shows every candidate and J is order-independent — all readouts coincide;
  decision-level LLN needs tail > H). iALS on prefix positives; calibration on a 20%
  user split (their held-out tails), arms evaluated on the remaining 80% of users.
  H = 20 (users need >= 105 events).

Readout arms (all on the same U0 state, paired users): Static (frozen root ranking),
greedy cos (its trajectory doubles as the alignment-measurement trajectory), Plan-1
(eq. (8), eta=1), Aligned (logistic calibration of internal components, fit on val),
plan1_coscal (cos-only calibration control), Popularity (train log-pop ranking
control), Oracle (hindsight top-H), and Plan-K (masked MCTS, reproduction config:
gamma=0.9, c_uct=1.0, width=20, n_sim=100, horizon=10) on a deterministic user
subsample (--plank-users, first N eval users).

Alignment measurement (along the greedy trajectory, per step, over live candidates):
Spearman/AUC of {plan1 value, cos, tau, delta_s, eta_term, log_pop} vs realized y
(labeled candidates only; the ambiguous band earns reward 0 but has no valid binary
label), plus per-step internal regret (best realized labeled y minus chosen reward).

Outputs: outputs/h11/kuairec_alignment_{protocol}_seed{k}.json per seed;
--merge pools per-seed files into kuairec_alignment_{protocol}.json with paired CI95
(per-user arrays are aligned across seeds by user id — LLN eval splits differ per
seed).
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

import run_kuairec_foldin as e5
from common import paired_bootstrap_ci
from mf_mdp.alignment import (AlignedRanker, MaskedMCTSConfig, internal_features,
                              masked_mcts_best_action, spearman, auc)
from mf_mdp.data.kuairec import TAU_NEG, TAU_POS, load_small_matrix
from mf_mdp.mdp import MFState
from mf_mdp.mf import train_ials

H_EPISODE = e5.H_EPISODE  # 20
LLN_TAIL = 100  # Amendment 1: leave-last-100 so that H=20 selects from 100 candidates
ETA = 1.0
SEEDS = (0, 1, 2, 3, 4)
CALIB_USERS = 800  # GTS: users whose validation window feeds calibration
CALIB_ROWS_PER_STEP = 32
MCTS_CFG = MaskedMCTSConfig(eta=ETA, gamma=0.9, c_uct=1.0, expansion_width=20,
                            n_simulations=100, horizon=10)
SCORE_NAMES = ("plan1", "cos", "tau", "delta_s", "eta_term", "log_pop")
ARMS = ("Static", "greedy", "plan1", "aligned", "plan1_coscal", "pop", "oracle",
        "mcts")


# --------------------------------------------------------------------------- helpers
def init_u0(V, A_base, hist):
    """Fresh U0 ArmState initialized from a user's labeled history events."""
    t, it, y, wr = hist
    labeled = y >= 0
    st = e5.ArmState(V, e5.IALS_CFG, A_base, "U0", 0.0)
    st.init_batch(t[-1] if len(t) else 0.0, it[labeled], y[labeled], t[labeled])
    return st


def score_vector(F):
    """Named internal scores from the feature matrix (plan1 = eq. (8) value)."""
    return {"plan1": F[:, 0] + ETA * F[:, 3], "cos": F[:, 0], "tau": F[:, 1],
            "delta_s": F[:, 2], "eta_term": F[:, 3], "log_pop": F[:, 4]}


def greedy_episode(st, V, vnorm, log_pop, consumed_pre, cand, cand_t, cand_y, cand_wr,
                   H, rng, collect_rows=False):
    """Greedy-cos episode; per-step alignment summaries + optional calibration rows.

    Returns (J, wr, alignment dict, rows). Alignment is computed over labeled live
    candidates; the ambiguous band earns reward 0 and is excluded from the metrics.
    rows is a list of (F, y) tuples for calibration (only when collect_rows).
    """
    n_items = len(V)
    pos = np.full(n_items, -1, dtype=np.int64)
    pos[cand] = np.arange(len(cand))
    avail = np.zeros(n_items, dtype=bool)
    avail[cand] = True
    avail &= ~consumed_pre
    rewards, wrs = [], []
    step_spe = {k: [] for k in SCORE_NAMES}
    step_auc = {k: [] for k in SCORE_NAMES}
    regrets = []
    rows = []
    for _ in range(H):
        live = np.flatnonzero(avail)
        if len(live) == 0:
            break
        F = internal_features(st, V, vnorm, log_pop, live, ETA)
        y_live = cand_y[pos[live]]
        labeled = y_live >= 0
        best_y = None
        if labeled.sum() >= 1:
            best_y = float(y_live[labeled].max())
        if labeled.sum() >= 2:
            scores = score_vector(F)
            for k, s in scores.items():
                step_spe[k].append(spearman(s[labeled], y_live[labeled].astype(float)))
                step_auc[k].append(auc(y_live[labeled].astype(float), s[labeled]))
        cos_live = F[:, 0]
        a_greedy = int(live[int(np.argmax(cos_live))])
        jg = int(pos[a_greedy])
        y_g = int(cand_y[jg])
        r_g = float(y_g if y_g >= 0 else 0)
        rewards.append(r_g)
        wrs.append(min(float(cand_wr[jg]), e5.WR_CLIP))
        if best_y is not None:
            regrets.append(best_y - r_g)
        if collect_rows and labeled.sum() >= 1:
            take = np.flatnonzero(labeled)
            if len(take) > CALIB_ROWS_PER_STEP:
                take = rng.choice(take, CALIB_ROWS_PER_STEP, replace=False)
            rows.append((F[take], y_live[take].astype(float)))
        avail[a_greedy] = False
        if y_g >= 0:
            st.observe(cand_t[jg], a_greedy, y_g)
    J = float(np.mean(rewards)) if rewards else float("nan")
    wr = float(np.mean(wrs)) if wrs else float("nan")
    align = {"spearman": {k: float(np.nanmean(v)) if v else float("nan")
                          for k, v in step_spe.items()},
             "auc": {k: float(np.nanmean(v)) if v else float("nan")
                     for k, v in step_auc.items()},
             "internal_regret": float(np.mean(regrets)) if regrets else float("nan"),
             "n_steps": len(rewards)}
    return J, wr, align, rows


def readout_episode(st, V, vnorm, log_pop, consumed_pre, cand, cand_t, cand_y, cand_wr,
                    H, mode, ranker=None):
    """One H-step episode with the given readout; returns (J, wr)."""
    n_items = len(V)
    pos = np.full(n_items, -1, dtype=np.int64)
    pos[cand] = np.arange(len(cand))
    avail = np.zeros(n_items, dtype=bool)
    avail[cand] = True
    avail &= ~consumed_pre
    rewards, wrs = [], []
    u0 = None
    for _ in range(H):
        live = np.flatnonzero(avail)
        if len(live) == 0:
            break
        if mode == "mcts":
            u = st.u()
            a = masked_mcts_best_action(V, MFState(P=st.matrices()[2], u=u,
                                                   consumed=()), avail, MCTS_CFG)
            if a < 0:
                break
        else:
            if mode == "static":
                if u0 is None:
                    u0 = st.u()
                u = u0
            else:
                u = st.u()
            if mode in ("greedy", "static"):
                un = np.linalg.norm(u)
                if un > 0:
                    s = (V[live] @ u) / (vnorm[live] * un)
                else:
                    s = np.zeros(len(live))
            elif mode == "plan1":
                F = internal_features(st, V, vnorm, log_pop, live, ETA)
                s = F[:, 0] + ETA * F[:, 3]
            elif mode == "aligned":
                F = internal_features(st, V, vnorm, log_pop, live, ETA)
                s = ranker.predict_proba(F)
            elif mode == "pop":
                s = log_pop[live]
            else:
                raise ValueError(f"unknown mode: {mode}")
            a = int(live[int(np.argmax(s))])
        j = int(pos[a])
        y_obs, wr_obs = int(cand_y[j]), float(cand_wr[j])
        rewards.append(float(y_obs if y_obs >= 0 else 0))
        wrs.append(min(wr_obs, e5.WR_CLIP))
        avail[a] = False
        if y_obs >= 0:
            st.observe(cand_t[j], a, y_obs)
    if not rewards:
        return float("nan"), float("nan")
    return float(np.mean(rewards)), float(np.mean(wrs))


def oracle_J(cand_y, H):
    obs = cand_y[cand_y >= 0]
    return float(np.mean(np.sort(obs)[-H:])) if len(obs) else float("nan")


# --------------------------------------------------------------------------- per-seed
def run_seed(seed, users_data, n_items, protocol, plank_users):
    t0 = time.time()
    rng = np.random.default_rng(500 + seed)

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
        windows = {}
        for ui, (t, it, y, wr) in enumerate(users_data):
            tr = t < t1
            va = (t >= t1) & (t < t2)
            pre = t < t2
            te = t >= t2
            consumed_tr = np.zeros(n_items, dtype=bool)
            consumed_tr[it[tr]] = True
            consumed_pre = np.zeros(n_items, dtype=bool)
            consumed_pre[it[pre]] = True
            windows[ui] = dict(
                hist_train=(t[tr], it[tr], y[tr], wr[tr]),
                hist_pretest=(t[pre], it[pre], y[pre], wr[pre]),
                val=(it[va], t[va], y[va], wr[va], consumed_tr),
                test=(it[te], t[te], y[te], wr[te], consumed_pre))
        eval_users = list(range(len(users_data)))
        calib_users = eval_users[:CALIB_USERS]
    else:  # lln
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
        n_cal = max(1, int(0.2 * len(perm)))
        calib_users = sorted(perm[:n_cal].tolist())
        eval_users = sorted(perm[n_cal:].tolist())
        windows = {}
        for ui in eligible:
            consumed_pre = np.zeros(n_items, dtype=bool)
            consumed_pre[prefix[ui][1]] = True
            windows[ui] = dict(hist_pretest=prefix[ui],
                               test=(*tail[ui], consumed_pre))

    def calib_episode(ui):
        w = windows[ui]
        hist = w["hist_train"] if protocol == "gts" else w["hist_pretest"]
        st = init_u0(V, A_base, hist)
        cand, cand_t, cand_y, cand_wr, consumed = w["val"] if protocol == "gts" \
            else w["test"]
        return greedy_episode(st, V, vnorm, log_pop, consumed, cand, cand_t, cand_y,
                              cand_wr, H_EPISODE, rng, collect_rows=True)

    # ---- calibration on validation outcomes only (never test)
    Xc, yc = [], []
    for ui in calib_users:
        _, _, _, rows = calib_episode(ui)
        for F, y in rows:
            Xc.append(F)
            yc.append(y)
    Xc = np.concatenate(Xc)
    yc = np.concatenate(yc)
    ranker_full = AlignedRanker().fit(Xc, yc)
    ranker_cos = AlignedRanker(feature_idx=(0,)).fit(Xc, yc)
    print(f"  seed {seed}: calibration rows={len(yc)} pos_rate={yc.mean():.3f} "
          f"({time.time()-t0:.0f}s)", flush=True)

    # ---- test episodes
    per_user = {a: {"J": [], "wr": []} for a in ARMS}
    align_users = []
    plank_set = set(eval_users[:plank_users])
    for n, ui in enumerate(eval_users):
        w = windows[ui]
        hist = w["hist_pretest"]
        cand, cand_t, cand_y, cand_wr, consumed_pre = w["test"]
        # greedy trajectory doubles as the alignment measurement
        st = init_u0(V, A_base, hist)
        J, wr, align, _ = greedy_episode(st, V, vnorm, log_pop, consumed_pre, cand,
                                         cand_t, cand_y, cand_wr, H_EPISODE, rng)
        per_user["greedy"]["J"].append(J)
        per_user["greedy"]["wr"].append(wr)
        align_users.append(align)
        for arm, mode, rk in (("Static", "static", None), ("plan1", "plan1", None),
                              ("aligned", "aligned", ranker_full),
                              ("plan1_coscal", "aligned", ranker_cos),
                              ("pop", "pop", None)):
            st = init_u0(V, A_base, hist)
            J, wr = readout_episode(st, V, vnorm, log_pop, consumed_pre, cand, cand_t,
                                    cand_y, cand_wr, H_EPISODE, mode, ranker=rk)
            per_user[arm]["J"].append(J)
            per_user[arm]["wr"].append(wr)
        if ui in plank_set:
            st = init_u0(V, A_base, hist)
            J, wr = readout_episode(st, V, vnorm, log_pop, consumed_pre, cand, cand_t,
                                    cand_y, cand_wr, H_EPISODE, "mcts")
            per_user["mcts"]["J"].append(J)
            per_user["mcts"]["wr"].append(wr)
        else:
            per_user["mcts"]["J"].append(float("nan"))
            per_user["mcts"]["wr"].append(float("nan"))
        per_user["oracle"]["J"].append(oracle_J(cand_y, H_EPISODE))
        per_user["oracle"]["wr"].append(float("nan"))
        if (n + 1) % 200 == 0:
            print(f"  seed {seed}: {n + 1}/{len(eval_users)} users "
                  f"({time.time()-t0:.0f}s)", flush=True)

    out = {"seed": seed, "protocol": protocol, "eval_users": eval_users,
           "n_calib_users": len(calib_users), "plank_users": len(plank_set),
           "calib": {"rows": int(len(yc)), "pos_rate": float(yc.mean())},
           "per_user": per_user, "alignment": align_users,
           "runtime_s": time.time() - t0}
    print(f"  seed {seed} done ({time.time()-t0:.0f}s)", flush=True)
    return out


# --------------------------------------------------------------------------- merge
def merge(per_seed, protocol):
    """Pool per-seed results, aligning per-user arrays across seeds by user id."""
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
    contrasts = [("plan1", "Static"), ("greedy", "Static"), ("mcts", "Static"),
                 ("aligned", "greedy"), ("aligned", "Static"), ("plan1_coscal", "greedy"),
                 ("pop", "greedy"), ("greedy", "oracle")]
    for a, b in contrasts:
        Dm = np.nanmean(J[a] - J[b], axis=0)
        Dm = Dm[~np.isnan(Dm)]
        out["arms"][a][f"delta_vs_{b}"] = float(Dm.mean())
        out["arms"][a][f"delta_vs_{b}_ci95"] = paired_bootstrap_ci(Dm)
        out["arms"][a][f"delta_vs_{b}_n"] = int(len(Dm))
    jg, ja, jo = (float(np.nanmean(J[k])) for k in ("greedy", "aligned", "oracle"))
    out["oracle_gap"] = {"greedy": jg, "aligned": ja, "oracle": jo,
                         "gap_total": jo - jg, "gap_closed_by_alignment": ja - jg,
                         "fraction_closed": (ja - jg) / (jo - jg) if jo > jg else None}
    # alignment summaries (per-user means across seeds, aligned by user id)
    scores = list(per_seed[0]["alignment"][0]["spearman"].keys())
    al = {}
    for k in scores:
        M_spe = np.full((len(per_seed), len(common_users)), np.nan)
        M_auc = np.full((len(per_seed), len(common_users)), np.nan)
        for si, ps in enumerate(per_seed):
            for u, alu in zip(ps["eval_users"], ps["alignment"]):
                i = uidx.get(u)
                if i is not None:
                    M_spe[si, i] = alu["spearman"][k]
                    M_auc[si, i] = alu["auc"][k]
        su = np.nanmean(M_spe, axis=0)
        au = np.nanmean(M_auc, axis=0)
        al[k] = {"spearman_mean": float(np.nanmean(su)),
                 "spearman_ci95": paired_bootstrap_ci(su[~np.isnan(su)]),
                 "auc_mean": float(np.nanmean(au)),
                 "auc_ci95": paired_bootstrap_ci(au[~np.isnan(au)])}
    out["alignment"] = al
    M_reg = np.full((len(per_seed), len(common_users)), np.nan)
    for si, ps in enumerate(per_seed):
        for u, alu in zip(ps["eval_users"], ps["alignment"]):
            i = uidx.get(u)
            if i is not None:
                M_reg[si, i] = alu["internal_regret"]
    out["internal_regret_mean"] = float(np.nanmean(M_reg))
    # per-user alignment vs per-user planning delta (within-dataset link)
    M_spe = np.full((len(per_seed), len(common_users)), np.nan)
    for si, ps in enumerate(per_seed):
        for u, alu in zip(ps["eval_users"], ps["alignment"]):
            i = uidx.get(u)
            if i is not None:
                M_spe[si, i] = alu["spearman"]["plan1"]
    spe_plan1 = np.nanmean(M_spe, axis=0)
    d_plan1 = np.nanmean(J["plan1"] - J["Static"], axis=0)
    m = ~np.isnan(spe_plan1) & ~np.isnan(d_plan1)
    out["alignment_predicts_deltaJ"] = {
        "spearman_per_user": spearman(spe_plan1[m], d_plan1[m]),
        "n_users": int(m.sum())}
    # H10 gate (design doc sec. 5)
    d = out["arms"]["aligned"]["delta_vs_greedy"]
    ci = out["arms"]["aligned"]["delta_vs_greedy_ci95"]
    out["h10_gate"] = {"headroom": d, "ci95": ci, "pass": bool(ci[0] > 0 and d >= 0.01)}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--protocol", choices=["gts", "lln"], default="gts")
    ap.add_argument("--seed", type=int, default=-1, help="-1 = all seeds sequentially")
    ap.add_argument("--seeds", type=int, default=len(SEEDS))
    ap.add_argument("--users", type=int, default=0, help="0 = all (smoke: subsample)")
    ap.add_argument("--plank-users", type=int, default=400)
    ap.add_argument("--tau-pos", type=float, default=TAU_POS)
    ap.add_argument("--tau-neg", type=float, default=TAU_NEG)
    ap.add_argument("--merge", action="store_true")
    ap.add_argument("--tag", default="")
    args = ap.parse_args()
    t0 = time.time()

    out_dir = Path(os.environ.get("MFMDP_OUTPUT_ROOT", "./outputs")) / "h11"
    out_dir.mkdir(parents=True, exist_ok=True)
    tag = f"_{args.tag}" if args.tag else ""

    if args.merge:
        per_seed = []
        for s in range(args.seeds):
            p = out_dir / f"kuairec_alignment_{args.protocol}_seed{s}{tag}.json"
            per_seed.append(json.loads(p.read_text()))
        merged = merge(per_seed, args.protocol)
        merged["config"] = {"protocol": args.protocol, "H": H_EPISODE, "eta": ETA,
                            "mcts": {k: v for k, v in vars(MCTS_CFG).items()},
                            "plank_users": args.plank_users,
                            "tau_pos": args.tau_pos, "tau_neg": args.tau_neg}
        path = out_dir / f"kuairec_alignment_{args.protocol}{tag}.json"
        path.write_text(json.dumps(merged))
        print(f"-> {path}")
        print(json.dumps(merged, indent=2)[:6000])
        return

    m = e5.dedup_first(load_small_matrix())
    y = m.labels(args.tau_pos, args.tau_neg)
    print(f"KuaiRec small_matrix: {m.n_users} users x {m.n_videos} items, {len(y)} "
          f"events ({time.time()-t0:.0f}s)", flush=True)
    users_data = e5.build_user_events(m, y)
    if args.users:
        rng = np.random.default_rng(0)
        keep = np.sort(rng.choice(len(users_data), args.users, replace=False))
        users_data = [users_data[i] for i in keep]
        print(f"subsample: {len(users_data)} users", flush=True)

    seeds = [args.seed] if args.seed >= 0 else list(range(args.seeds))
    for s in seeds:
        res = run_seed(s, users_data, m.n_videos, args.protocol, args.plank_users)
        res["git"] = _git_info()
        path = out_dir / f"kuairec_alignment_{args.protocol}_seed{s}{tag}.json"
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
