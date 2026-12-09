"""H14 E14-1 runner: one Env-F cell = scale x dynamics arm x rep x policy.

The grid over (cell, rep, policy) is driven by a shell loop or a driver script;
each invocation trains the rep's world model from scratch on the same seeded logs
(logs are cached per cell in npz so arms stay paired).

Pipeline:
  1. build Env-F catalog (seeded) [cache]
  2. generate train/val logs + eval users with burn-in prefixes [cache]
  3. iALS on train engages -> V  [cache]
  4. rep: (gru: train cell) -> assemble features -> fit heads -> WorldModel
  5. evaluate the policy in the TRUE env (fork-Pool over user chunks)
  6. E14-0 aliasing gate on eval prefixes
  7. JSON: J summary + predictive metrics + gate stats

Usage:
  python experiments/h14/run_env_f.py --config configs/h14/env_f_small.yaml \
      --kind mf_fatigue --policy plan1 --out outputs/h14/cell_small_mf_fatigue_plan1.json
"""

from __future__ import annotations

import argparse
import copy
import json
import os
import sys
import time
from multiprocessing import get_context

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))

from mf_mdp.envs.env_f import EnvF, EnvFConfig
from mf_mdp.mf import train_ials, IALSConfig
from mf_mdp.models.response import (roc_auc, expected_calibration_error, log_loss,
                                    LogisticResponseModel)
from mf_mdp.models.reward import fit_ridge

from mf_mdp.h14.reps import Rep
from mf_mdp.h14.world import (GRUCellWrapper, assemble_features, fit_structured_heads,
                              attach_heads, FeatureMap)
from mf_mdp.h14.evaluate import (run_learned_chunk, run_true_chunk, summarize,
                                 init_worker_wm, init_worker_true)
from mf_mdp.h14.aliasing import find_aliasing_pairs, oracle_action_mismatch

CACHE_DIR = os.path.join(os.path.dirname(__file__), "..", "..", "outputs", "h14", "cache")


# ----------------------------------------------------------------- log generation

def generate_logs(env: EnvF, n_users: int, seed: int, eps: float = 0.2) -> dict:
    """Lockstep behavior-policy rollouts for n_users (LLN-style prefix-free logs:
    episodes start from fresh satiation; eval users get burn-in separately)."""
    cfg = env.cfg
    rng = np.random.default_rng(seed)
    t = env.sample_taste(n_users, rng)
    s = env.zero_satiation(n_users)
    lengths = np.full(n_users, cfg.horizon, dtype=np.int64)
    items = np.empty((n_users, cfg.horizon), dtype=np.int64)
    cats = np.empty((n_users, cfg.horizon), dtype=np.int64)
    y_arr = np.zeros((n_users, cfg.horizon))
    dt_arr = np.zeros((n_users, cfg.horizon))
    r_arr = np.zeros((n_users, cfg.horizon))
    term_arr = np.zeros((n_users, cfg.horizon))
    alive = np.ones(n_users, dtype=bool)
    tb = t.copy()  # baseline taste anchor for the drift
    for step in range(cfg.horizon):
        pool = env.behavior_candidates(t, s)
        a = env.true_greedy(t, s, eps, rng, pool)
        r, term, s, t, engaged, dt = env.step(t, s, a, rng, tb)
        items[:, step] = a
        cats[:, step] = env.cat[a]
        y_arr[:, step] = engaged
        dt_arr[:, step] = dt
        r_arr[:, step] = r
        term_arr[:, step] = term
        lengths[alive & term] = step + 1
        alive &= ~term
    keep = (np.arange(cfg.horizon)[None, :] < lengths[:, None]).ravel()
    out = {
        "items": items.ravel()[keep],
        "cats": cats.ravel()[keep],
        "y": y_arr.ravel()[keep],
        "dt": dt_arr.ravel()[keep],
        "r": r_arr.ravel()[keep],
        "term": term_arr.ravel()[keep],
        "lengths": lengths,
        "offsets": np.concatenate([[0], np.cumsum(lengths)[:-1]]),
        "users": np.arange(n_users),
        "taste": t,
        "sat_end": s,
        "n_categories": cfg.n_categories,
    }
    return out


def make_eval_users(env: EnvF, n_users: int, burn_in: int, seed: int,
                    eps: float = 0.2):
    """Eval users: behavior-policy burn-in -> (prefix events, post-prefix satiation).
    Episodes start from the post-prefix TRUE state; rep states init from the prefix."""
    rng = np.random.default_rng(seed)
    t = env.sample_taste(n_users, rng)
    s = env.zero_satiation(n_users)
    tb = t.copy()
    prefixes = []
    for u in range(n_users):
        items, cats, ys, dts = [], [], [], []
        for step in range(burn_in):
            pool = env.behavior_candidates(t[u : u + 1], s[u : u + 1])
            a = env.true_greedy(t[u : u + 1], s[u : u + 1], eps, rng, pool)[0]
            _, _, s[u : u + 1], t[u : u + 1], engaged, dt = env.step(
                t[u : u + 1], s[u : u + 1], np.array([a]), rng, tb[u : u + 1])
            items.append(a)
            cats.append(int(env.cat[a]))
            ys.append(float(engaged[0]))
            dts.append(float(dt[0]))
        prefixes.append((np.asarray(items), np.asarray(cats),
                         np.asarray(ys), np.asarray(dts)))
    return t, s, prefixes


# ----------------------------------------------------------------- cell cache

def cell_cache(env_cfg: EnvFConfig, data_cfg: dict, ials_cfg: IALSConfig):
    """Build or load the seeded catalog/logs/factors shared by all arms of a cell."""
    key = (f"N{env_cfg.n_items}_C{env_cfg.n_categories}_d{env_cfg.dim}"
           f"_b{env_cfg.sat_beta}_k{env_cfg.sat_kappa}_t{env_cfg.rec_tau}"
           f"_ap{env_cfg.taste_alpha_pos}_an{env_cfg.taste_alpha_neg}"
           f"_td{env_cfg.taste_drift}"
           f"_H{env_cfg.horizon}_dt{env_cfg.dt_sigma}"
           f"_tr{data_cfg['n_train']}_va{data_cfg['n_val']}_ev{data_cfg['n_eval']}")
    os.makedirs(CACHE_DIR, exist_ok=True)
    path = os.path.join(CACHE_DIR, key + ".npz")
    if os.path.exists(path):
        return np.load(path, allow_pickle=True)
    env = EnvF(env_cfg)
    train = generate_logs(env, data_cfg["n_train"], seed=100, eps=data_cfg.get("eps", 0.2))
    val = generate_logs(env, data_cfg["n_val"], seed=200, eps=data_cfg.get("eps", 0.2))
    burn_in = data_cfg.get("burn_in", 12)
    t_ev, s_ev, prefixes = make_eval_users(env, data_cfg["n_eval"], burn_in,
                                           seed=300, eps=data_cfg.get("eps", 0.2))
    user_of_event = np.repeat(np.arange(len(train["users"])), train["lengths"])
    engaged = train["y"] == 1
    positives = np.stack([user_of_event[engaged], train["items"][engaged]], axis=1)
    U_mf, V = train_ials(positives.astype(np.int64), len(train["users"]),
                         env.cfg.n_items, ials_cfg, seed=0)
    pref_arrays = {}
    for u, p in enumerate(prefixes):
        pref_arrays[f"pref_items_{u}"] = p[0]
        pref_arrays[f"pref_cats_{u}"] = p[1]
        pref_arrays[f"pref_y_{u}"] = p[2]
        pref_arrays[f"pref_dt_{u}"] = p[3]
    tmp = path + f".tmp{os.getpid()}.npz"  # numpy appends '.npz'; keep it in the name
    np.savez_compressed(
        tmp,
        V=V, q=env.q, cat=env.cat,
        train_items=train["items"], train_cats=train["cats"], train_y=train["y"],
        train_dt=train["dt"], train_r=train["r"], train_term=train["term"],
        train_lengths=train["lengths"], train_offsets=train["offsets"],
        val_items=val["items"], val_cats=val["cats"], val_y=val["y"],
        val_dt=val["dt"], val_r=val["r"], val_term=val["term"],
        val_lengths=val["lengths"], val_offsets=val["offsets"],
        ev_t=t_ev, ev_s=s_ev, **pref_arrays,
    )
    os.replace(tmp, path)  # atomic publish; a concurrent builder overwrites harmlessly
    return np.load(path, allow_pickle=True)


def unpack_trajs(z, split: str) -> dict:
    return {
        "items": z[f"{split}_items"], "cats": z[f"{split}_cats"], "y": z[f"{split}_y"],
        "dt": z[f"{split}_dt"], "r": z[f"{split}_r"], "term": z[f"{split}_term"],
        "lengths": z[f"{split}_lengths"], "offsets": z[f"{split}_offsets"],
        "users": np.arange(len(z[f"{split}_lengths"])),
        "E": z["V"], "q": z["q"],
        "n_categories": int(z["cat"].max()) + 1,
    }


# ----------------------------------------------------------------- world model

def fit_world_model(rep_kind: str, rep_cfg: dict, train: dict, val: dict,
                    V: np.ndarray, q: np.ndarray, cat: np.ndarray,
                    ials_A0: np.ndarray, dt_plan: float, seed: int) -> tuple:
    info: dict = {}
    n_categories = train["n_categories"]
    gru_cell = None
    if "gru" in rep_kind:
        cell = GRUCellWrapper(V.shape[1], rep_cfg.get("gru_hidden", 32), seed=seed)
        t0 = time.time()
        cell.fit(train, epochs=rep_cfg.get("gru_epochs", 10),
                 control=rep_cfg.get("gru_control", "clean"), seed=seed,
                 log_every=rep_cfg.get("gru_log_every", 5))
        info["gru_fit_sec"] = round(time.time() - t0, 1)
        gru_cell = cell
    tau_hat = rep_cfg.get("tau_hat", 3.0)
    if rep_kind == "mf_fatigue":
        best = (None, np.inf)
        for tau in rep_cfg.get("tau_grid", [1.0, 2.0, 3.0, 5.0]):
            rep_t = Rep(rep_kind, n_categories=n_categories, tau_hat=float(tau),
                        ials_alpha=rep_cfg.get("ials_alpha", 1.0))
            Xt, yt, rt, tt, *_ = assemble_features(rep_t, train, V, cat, ials_A0)
            heads = fit_structured_heads(rep_t, Xt, yt, rt, tt)
            Xv, yv, *_ = assemble_features(rep_t, val, V, cat, ials_A0)
            p = 1.0 / (1.0 + np.exp(-np.clip(Xv @ heads["resp_w"] + heads["resp_b"], -30, 30)))
            ll = log_loss(yv, p)
            if ll < best[1]:
                best = (tau, ll)
        tau_hat = float(best[0])
        info["tau_hat"] = tau_hat
        info["tau_val_logloss"] = float(best[1])
    rep = Rep(rep_kind, n_categories=n_categories, tau_hat=tau_hat,
              recency_k=rep_cfg.get("recency_k", 10), gru_cell=gru_cell,
              ials_alpha=rep_cfg.get("ials_alpha", 1.0))
    X, y, r, term, *_ = assemble_features(rep, train, V, cat, ials_A0)
    if "gru" in rep_kind:
        hw, hb = gru_cell.head_weights()
        fmap = FeatureMap(rep, V.shape[1], q)
        resp_w = np.zeros(fmap.size)
        h = gru_cell.hidden
        resp_w[fmap.slices["z"]] = hw[:h]
        resp_w[fmap.slices["e"]] = hw[h : h + V.shape[1]]
        resp_w[fmap.slices["q"]] = hw[h + V.shape[1] :]
        heads = {"resp_w": resp_w, "resp_b": hb}
        engaged = y == 1
        rew_full = fit_ridge(X[engaged], r[engaged], 1.0)
        from mf_mdp.h14.world import _fit_logistic_standardized
        haz_w, haz_b = _fit_logistic_standardized(X, term, 1e-3, 0.5, 300)
        heads.update({"rew_w": rew_full[:-1], "rew_b": float(rew_full[-1]),
                      "haz_w": haz_w, "haz_b": haz_b})
    else:
        heads = fit_structured_heads(rep, X, y, r, term)
    Xv, yv, *_ = assemble_features(rep, val, V, cat, ials_A0)
    pv = 1.0 / (1.0 + np.exp(-np.clip(Xv @ heads["resp_w"] + heads["resp_b"], -30, 30)))
    info.update({"val_auc": round(roc_auc(yv, pv), 4),
                 "val_ece": round(expected_calibration_error(yv, pv), 4)})
    wm = attach_heads(rep, V, q, cat, heads, dt_plan=dt_plan)
    return rep, wm, info


# ----------------------------------------------------------------- evaluation

def _chunked(t0, s0, prefixes, n_episodes, seed, n_chunks):
    idx = np.array_split(np.arange(len(t0)), n_chunks)
    return [(t0[i], s0[i], [prefixes[j] for j in i], n_episodes, seed + 7919 * k)
            for k, i in enumerate(idx)]


def eval_policy(env_cfg_dict, rep_kind, wm, kind, users, n_episodes, seeds, kwargs,
                ials_A0, n_procs) -> dict[int, np.ndarray]:
    # spawn (not fork): the parent runs BLAS-backed fits before this point, and
    # forking a multithreaded numpy process deadlocked the pool workers (hours
    # of silent repopulation loops, found by py-spy 2026-12-09).
    ctx = get_context("spawn")
    wm_nocat = None
    if wm is not None:
        wm_nocat = copy.deepcopy(wm)
        wm_nocat.E = wm_nocat.q = wm_nocat.cat = None
    results: dict[int, np.ndarray] = {}
    for sd in seeds:
        if kind == "__true__":
            init, args_extra = init_worker_true, (env_cfg_dict, users["true_kind"], kwargs)
        else:
            init = init_worker_wm
            args_extra = (env_cfg_dict, kind, kwargs, wm_nocat, ials_A0)
        with ctx.Pool(n_procs, initializer=init, initargs=args_extra) as pool:
            args = _chunked(users["t"], users["s"], users["prefixes"], n_episodes,
                            int(sd), n_procs)
            fn = run_true_chunk if kind == "__true__" else run_learned_chunk
            out = pool.map(fn, args)
        results[int(sd)] = np.concatenate([np.asarray(c) for c in out])
    return results


# ----------------------------------------------------------------- main

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--kind", required=True,
                    help="rep kind or __true__ (oracle policy)")
    ap.add_argument("--policy", default="greedy", help="greedy | plan1 | planK")
    ap.add_argument("--true-policy", default="greedy", help="for --kind __true__")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    import yaml
    with open(args.config) as f:
        cfg = yaml.safe_load(f)

    t_start = time.time()
    env_cfg = EnvFConfig(**{**cfg["env"], "seed": cfg["env"].get("seed", 0)})
    env_cfg_dict = {k: getattr(env_cfg, k) for k in EnvFConfig.__dataclass_fields__}
    ials_cfg = IALSConfig(**cfg.get("ials", {}))
    z = cell_cache(env_cfg, cfg["data"], ials_cfg)
    V, q, cat = z["V"], z["q"], z["cat"]
    ials_A0 = V.T @ V + ials_cfg.lam * np.eye(ials_cfg.dim)
    train, val = unpack_trajs(z, "train"), unpack_trajs(z, "val")
    n_eval = len(z["ev_t"])
    prefixes = [(z[f"pref_items_{u}"], z[f"pref_cats_{u}"], z[f"pref_y_{u}"],
                 z[f"pref_dt_{u}"]) for u in range(n_eval)]
    users = {"t": z["ev_t"], "s": z["ev_s"], "prefixes": prefixes,
             "true_kind": args.true_policy}
    print(f"[cell] N={env_cfg.n_items} beta={env_cfg.sat_beta} "
          f"train={int(train['lengths'].sum())}ev events", flush=True)

    dt_plan = float(np.exp(0.5 * env_cfg.dt_sigma ** 2))
    if args.kind == "__true__":
        rep, wm, info = None, None, {}
    else:
        rep, wm, info = fit_world_model(args.kind, cfg.get("rep", {}), train, val,
                                        V, q, cat, ials_A0, dt_plan, seed=0)
        print(f"[wm] {args.kind} {info}", flush=True)

    # tier-B (planK / true planK): cap eval users — deep search on the full eval
    # set would take many hours at flagship scale; contrasts stay paired because
    # every arm uses the SAME first tierB_users users.
    n_eval_eff = n_eval
    if args.policy == "planK":
        n_eval_eff = min(n_eval, cfg.get("tierB_users", 3000))
        users = {"t": users["t"][:n_eval_eff], "s": users["s"][:n_eval_eff],
                 "prefixes": users["prefixes"][:n_eval_eff],
                 "true_kind": users["true_kind"]}
        prefixes = prefixes[:n_eval_eff]
        print(f"[tierB] planK capped to {n_eval_eff} users", flush=True)

    policy_cfg = cfg.get("policy", {})
    kwargs = {k: policy_cfg[k] for k in ("l", "nsim", "depth", "c_uct", "leaf_pool")
              if k in policy_cfg}
    true_cfg = cfg.get("true_policy", {})
    true_kwargs = {k: true_cfg[k] for k in ("top_cats", "per_cat", "nsim", "depth", "c_uct")
                   if k in true_cfg}
    kind = "__true__" if args.kind == "__true__" else args.policy
    returns = eval_policy(env_cfg_dict, args.kind, wm, kind, users,
                          cfg["data"].get("n_episodes", 3),
                          cfg.get("seeds", [0, 1, 2, 3, 4]),
                          true_kwargs if kind == "__true__" else kwargs,
                          ials_A0, cfg.get("n_procs", 8))

    gate = {}
    if rep is not None and rep.use_mf:
        n_gate = len(prefixes)  # tier-B cap may have shortened prefixes
        U = np.stack([rep.init_state(*prefixes[u], V, ials_A0).mf.u
                      for u in range(n_gate)])
        pairs = find_aliasing_pairs(U, users["s"], **cfg.get("aliasing", {}))
        mism, deltas = oracle_action_mismatch(EnvF(env_cfg), users["t"], users["s"], pairs)
        gate = {"n_pairs": int(len(pairs)), "mismatch_rate": float(mism),
                "delta_mean": float(deltas.mean()) if len(deltas) else 0.0,
                "delta_p90": float(np.quantile(deltas, 0.9)) if len(deltas) else 0.0}

    out = {
        "config": cfg, "kind": args.kind, "policy": args.policy,
        "wall_time_sec": round(time.time() - t_start, 1),
        "world_model_info": info,
        "summary": summarize(returns),
        "aliasing_gate": gate,
    }
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(out, f, indent=2)
    print(f"[done] {args.kind}/{args.policy} J={out['summary']['mean']:.4f} "
          f"+- {out['summary']['se_over_seeds']:.4f} gate={gate} "
          f"({out['wall_time_sec']}s) -> {args.out}", flush=True)


if __name__ == "__main__":
    main()
