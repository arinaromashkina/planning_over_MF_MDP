"""H6 feedback ablation — which channel carries the gain, and under what violations
the update rules break (design doc sec. 6-7). Output: outputs/h6/foldin_ablation.json

Sections (all in the TRUE Env-C; iALS item factors are retrained per seed/regime and
frozen within a cell; closed loops reuse the frozen Plan-1 of the main runner):

  S1 replay_tracking   filter quality WITHOUT the planner: replay logged streams
                       (L=24) through each update rule, measure 1-cos(u_t, theta_t);
                       stationary control + drift_strong; plus a taste-shift change
                       point at t=12 (adaptation speed).
  S2 neg_dose          closed-loop J of U2 over neg_extra dose
                       {0 (=U1 equality control), .125, .25, .5, 1, 2}x alpha.
  S3 u3_alpha          closed-loop J of U3 over alpha_minus {0.25, .5, 1, 2, 4}
                       (alpha_plus = 1, decay 0.15).
  S4 label_noise       closed-loop J under flipped response labels p in {0, .1, .2}.
  S5 violation_control "non-interaction = negative" mistake: U2 tracker fed 2 fake
                       exposed y=0 events per step on random UNEXPOSED items — must
                       degrade vs U0 (doc sec. 2 critical rule).
  S6 predictive_transfer  per-arm MF-state features -> logistic response model,
                       holdout log-loss/AUC/Brier/ECE, plus a matched closed-loop J
                       at the same seeds — does predictive gain transfer to J?
"""

from __future__ import annotations

import argparse
import itertools
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from common import (behavior_policy, evaluate_closed_loop, log_trajectories,
                    paired_bootstrap_ci, positives_from_trajs, tracker_factory)
from mf_mdp.dynamic import DynamicFoldInConfig, DynamicUserTracker, Event
from mf_mdp.envs.continuous_env import EnvC, EnvCConfig, gen_theta0s
from mf_mdp.mf import train_ials
from mf_mdp.models.features import FeatureEncoder, features_for
from mf_mdp.models.response import (LogisticResponseModel, brier_score,
                                    expected_calibration_error, log_loss, roc_auc)
from run_dynamic_foldin import IALS_CFG, PLANNER_CFG, REGIMES

REPLAY_L = 24
CP_T = 12

_counter = itertools.count()


def make_env(regime, seed, H=12):
    over = {k: v for k, v in REGIMES[regime].items() if k != "theta0"}
    return EnvC(EnvCConfig(seed=seed, H=H, **over))


def train_V(env, seed, n_train=2500):
    rng = np.random.default_rng(seed)
    thetas = gen_theta0s(n_train, env, seed=1000 + seed)
    trajs = log_trajectories(env, thetas, rng)
    positives = positives_from_trajs(trajs, n_train)
    _, V = train_ials(positives, n_train, env.n_items, IALS_CFG, seed=seed)
    return V, positives


def f(x):
    return float(x)


# --------------------------------------------------------------------- S1 replay

def gen_replay(env, thetas, rng, L, change_point=None):
    """Roll behavior policy recording (theta_before, item, y); optional taste shift:
    theta re-drawn from the prior at t = change_point."""
    out = []
    for theta in thetas:
        th, fat, consumed = theta.copy(), 0, set()
        rec = []
        for t in range(L):
            if change_point is not None and t == change_point:
                th = rng.normal(0.0, 1.0, env.cfg.d)
                th /= np.linalg.norm(th)
            i = behavior_policy(env, th, fat, consumed, rng)
            rec.append([th.copy(), i, 0])
            r, term, th, nf, engaged = env.step(th, fat, i, rng)
            rec[-1][2] = int(engaged)
            consumed.add(i)
            if term:
                break
            fat = nf
        out.append(rec)
    return out


def replay_errors(make_tracker, replays):
    """Per-step 1-cos(u_t, theta_t) per user."""
    errs = []
    for rec in replays:
        tr = make_tracker()
        eu = []
        for t, (theta, i, y) in enumerate(rec):
            st = tr.state(t)
            un = np.linalg.norm(st.u)
            eu.append(1.0 - f(st.u @ theta) / (un * np.linalg.norm(theta)) if un > 0 else 1.0)
            tr.observe(Event(t=t, item=i, y=y, exposed=True))
        errs.append(eu)
    return errs


def _pad_nan(errs, L):
    pad = np.full((len(errs), L), np.nan)
    for i, e in enumerate(errs):
        pad[i, : len(e)] = e
    return pad


def s1_replay_tracking(seeds):
    arms = {
        "U0": lambda V: tracker_factory(V, IALS_CFG, "U0"),
        "U1_d05": lambda V: tracker_factory(V, IALS_CFG, "U1", decay=0.05),
        "U1_d15": lambda V: tracker_factory(V, IALS_CFG, "U1", decay=0.15),
        "U1_d30": lambda V: tracker_factory(V, IALS_CFG, "U1", decay=0.30),
        "U2": lambda V: tracker_factory(V, IALS_CFG, "U2", decay=0.15),
        "U3": lambda V: tracker_factory(V, IALS_CFG, "U3", decay=0.15,
                                        alpha_plus=1.0, alpha_minus=1.0),
    }
    out = {}
    for regime, with_cp in (("stationary", False), ("drift_strong", True)):
        agg, cp_agg = {n: [] for n in arms}, {n: [] for n in arms}
        for seed in seeds:
            env = make_env(regime, seed)
            V, _ = train_V(env, seed)
            rng = np.random.default_rng(seed * 7 + 1)
            thetas = gen_theta0s(400, env, seed=3100 + seed)
            replays = gen_replay(env, thetas, rng, REPLAY_L)
            replays_cp = (gen_replay(env, thetas, rng, REPLAY_L, change_point=CP_T)
                          if with_cp else None)
            for name, mk in arms.items():
                pad = _pad_nan(replay_errors(mk(V), replays), REPLAY_L)
                agg[name].append(f(np.nanmean(pad)))
                if with_cp:
                    m = np.nanmean(_pad_nan(replay_errors(mk(V), replays_cp), REPLAY_L), axis=0)
                    cp_agg[name].append([m[CP_T + k] if CP_T + k < len(m) else np.nan
                                         for k in (1, 3, 6, 11)])
        res = {}
        for name in arms:
            res[name] = {"mean_err": f(np.mean(agg[name]))}
            if with_cp:
                cps = np.array(cp_agg[name])  # seeds x 4
                res[name]["change_point_err"] = {
                    "cp+1": f(np.nanmean(cps[:, 0])), "cp+3": f(np.nanmean(cps[:, 1])),
                    "cp+6": f(np.nanmean(cps[:, 2])), "cp+11": f(np.nanmean(cps[:, 3]))}
        out[regime] = res
    return out


# ------------------------------------------------------------- closed-loop cells

def eval_users(env, seed, n=200):
    return (gen_theta0s(n, env, seed=5000 + seed),
            [seed * 1000003 + k for k in range(n)])


def s2_neg_dose(seeds):
    doses = [0.0, 1.25, 2.5, 5.0, 10.0, 20.0]
    per_user = {d: [] for d in doses}
    for seed in seeds:
        env = make_env("drift_medium", seed)
        V, _ = train_V(env, seed)
        thetas, useeds = eval_users(env, seed)
        for d in doses:
            rets, _ = evaluate_closed_loop(tracker_factory(
                V, IALS_CFG, "U2", decay=0.15, neg_extra=d), V, env, thetas, PLANNER_CFG, useeds)
            per_user[d].append(rets)
    res = {}
    base = np.mean(per_user[0.0], axis=0)
    res["ne=0 (==U1, equality control)"] = {"J": f(np.mean(base))}
    for d in doses[1:]:
        pu = np.mean(per_user[d], axis=0)
        diff = pu - base
        res[f"ne={d}"] = {"J": f(np.mean(pu)),
                          "dJ_vs_ne0": {"mean": f(np.mean(diff)),
                                        "ci95": paired_bootstrap_ci(diff)}}
    return res


def s3_u3_alpha(seeds):
    alphas = [0.25, 0.5, 1.0, 2.0, 4.0]
    per_user = {a: [] for a in alphas}
    per_user_u0 = []
    for seed in seeds:
        env = make_env("drift_medium", seed)
        V, _ = train_V(env, seed)
        thetas, useeds = eval_users(env, seed)
        rets, _ = evaluate_closed_loop(tracker_factory(V, IALS_CFG, "U0"), V, env,
                                       thetas, PLANNER_CFG, useeds)
        per_user_u0.append(rets)
        for a in alphas:
            rets, _ = evaluate_closed_loop(tracker_factory(
                V, IALS_CFG, "U3", decay=0.15, alpha_plus=1.0, alpha_minus=a),
                V, env, thetas, PLANNER_CFG, useeds)
            per_user[a].append(rets)
    base = np.mean(per_user_u0, axis=0)
    res = {"U0": {"J": f(np.mean(base))}}
    for a in alphas:
        pu = np.mean(per_user[a], axis=0)
        diff = pu - base
        res[f"alpha_minus={a}"] = {"J": f(np.mean(pu)),
                                   "dJ_vs_U0": {"mean": f(np.mean(diff)),
                                                "ci95": paired_bootstrap_ci(diff)}}
    return res


# ------------------------------------------------------------------ S4 label noise

class NoisyTracker:
    """Wraps any H6 tracker flipping observed labels with prob p (per-episode RNG,
    deterministic via a global counter — reproducible across runs)."""

    def __init__(self, V, kind, p, **cfg_kw):
        self.inner = DynamicUserTracker(V, IALS_CFG,
                                        DynamicFoldInConfig(kind=kind, **cfg_kw))
        self.p = p
        self.rng = np.random.default_rng(4242 + next(_counter))

    def state(self, t):
        return self.inner.state(t)

    def observe(self, e):
        if e.exposed and self.p > 0 and self.rng.random() < self.p:
            e = Event(e.t, e.item, 1 - e.y, e.exposed)
        self.inner.observe(e)


def s4_label_noise(seeds):
    arms = ["U0", "U2", "U3"]
    noises = [0.0, 0.1, 0.2]
    per_user = {(a, p): [] for a in arms for p in noises}
    for seed in seeds:
        env = make_env("drift_medium", seed)
        V, _ = train_V(env, seed)
        thetas, useeds = eval_users(env, seed)
        for a in arms:
            for p in noises:
                def mk(V, a=a, p=p):
                    return lambda: NoisyTracker(V, a, p, decay=0.15,
                                                **({"alpha_plus": 1.0, "alpha_minus": 1.0}
                                                   if a == "U3" else {}))
                rets, _ = evaluate_closed_loop(mk(V), V, env, thetas, PLANNER_CFG, useeds)
                per_user[(a, p)].append(rets)
    res = {}
    for a in arms:
        for p in noises:
            pu = np.mean(per_user[(a, p)], axis=0)
            entry = {"J": f(np.mean(pu)), "J_std": f(np.std(pu))}
            if p > 0:
                diff = pu - np.mean(per_user[(a, 0.0)], axis=0)
                entry["dJ_vs_clean"] = {"mean": f(np.mean(diff)),
                                        "ci95": paired_bootstrap_ci(diff)}
            res[f"{a}_p{p}"] = entry
    return res


# ------------------------------------------------------------- S5 violation control

def s5_violation_control(seeds, n_fake=1):
    """Critical-rule violation: treat n_fake random UNEXPOSED items per step as y=0
    negatives. The naive arm claims exposure that never happened; it must degrade.
    (n_fake = 1 keeps the consumed set <= 24 < n_items, so episodes stay recommendable;
    the harm must come from corrupted geometry, not from exhausting the catalog.)"""
    per_user = {"U0": [], "U2": [], "naive_neg": []}
    for seed in seeds:
        env = make_env("drift_medium", seed)
        V, _ = train_V(env, seed)
        thetas, useeds = eval_users(env, seed)
        rets, _ = evaluate_closed_loop(tracker_factory(V, IALS_CFG, "U0"), V, env,
                                       thetas, PLANNER_CFG, useeds)
        per_user["U0"].append(rets)
        rets, _ = evaluate_closed_loop(tracker_factory(V, IALS_CFG, "U2", decay=0.15),
                                       V, env, thetas, PLANNER_CFG, useeds)
        per_user["U2"].append(rets)

        def after_observe(t, tr, shown, rng):
            consumed = set(tr.state(t).consumed)
            cand = [x for x in range(env.n_items) if x not in consumed and x != shown]
            if not cand:
                return
            for j in rng.choice(len(cand), size=min(n_fake, len(cand)), replace=False):
                tr.observe(Event(t=t, item=cand[int(j)], y=0, exposed=True))

        rets, _ = evaluate_closed_loop(tracker_factory(V, IALS_CFG, "U2", decay=0.15),
                                       V, env, thetas, PLANNER_CFG, useeds,
                                       after_observe=after_observe)
        per_user["naive_neg"].append(rets)
    base = np.mean(per_user["U0"], axis=0)
    res = {}
    for name in per_user:
        pu = np.mean(per_user[name], axis=0)
        diff = pu - base
        res[name] = {"J": f(np.mean(pu)), "dJ_vs_U0": {"mean": f(np.mean(diff)),
                                                        "ci95": paired_bootstrap_ci(diff)}}
    return res


# ------------------------------------------------------------------ S6 predictive

def replay_features(make_tracker, V, log_pop, trajs):
    X, y = [], []
    for traj in trajs:
        tr = make_tracker()
        for t, (i, e, _term) in enumerate(traj):
            st = tr.state(t)
            X.append(features_for(st, V, i, log_pop))
            y.append(float(e))
            tr.observe(Event(t=t, item=i, y=e, exposed=True))
    return np.vstack(X), np.asarray(y)


def s6_predictive_transfer(seeds, n_train=1200, n_val=400):
    arms = {
        "U0": lambda V: tracker_factory(V, IALS_CFG, "U0"),
        "U1": lambda V: tracker_factory(V, IALS_CFG, "U1", decay=0.15),
        "U2": lambda V: tracker_factory(V, IALS_CFG, "U2", decay=0.15),
        "U3": lambda V: tracker_factory(V, IALS_CFG, "U3", decay=0.15,
                                        alpha_plus=1.0, alpha_minus=1.0),
    }
    metrics, closed = {}, {a: [] for a in arms}
    for seed in seeds:
        env = make_env("drift_medium", seed)
        V, positives = train_V(env, seed, n_train=n_train)
        log_pop = np.log1p(np.bincount(positives[:, 1], minlength=env.n_items).astype(float))
        train_trajs = log_trajectories(env, gen_theta0s(n_train, env, seed=1100 + seed),
                                       np.random.default_rng(seed))
        val_trajs = log_trajectories(env, gen_theta0s(n_val, env, seed=5100 + seed),
                                     np.random.default_rng(seed + 5))
        thetas, useeds = eval_users(env, seed)
        for name, mk in arms.items():
            Xtr, ytr = replay_features(mk(V), V, log_pop, train_trajs)
            Xva, yva = replay_features(mk(V), V, log_pop, val_trajs)
            enc = FeatureEncoder()
            model = LogisticResponseModel(l2=1e-3, lr=0.5, n_steps=500)
            model.fit(enc.fit_transform(Xtr), ytr)
            p = model.predict_proba(enc.transform(Xva))
            metrics.setdefault(name, []).append(
                {"log_loss": f(log_loss(yva, p)), "brier": f(brier_score(yva, p)),
                 "auc": f(roc_auc(yva, p)), "ece": f(expected_calibration_error(yva, p))})
            rets, _ = evaluate_closed_loop(mk(V), V, env, thetas, PLANNER_CFG, useeds)
            closed[name].append(rets)
    out_metrics, out_closed = {}, {}
    for name in arms:
        mm = metrics[name]
        out_metrics[name] = {k: f(np.mean([m[k] for m in mm])) for k in mm[0]}
        pu = np.mean(closed[name], axis=0)
        out_closed[name] = {"J": f(np.mean(pu))}
    base_j, base_ll = out_closed["U0"]["J"], out_metrics["U0"]["log_loss"]
    for name in arms:
        out_closed[name]["dJ_vs_U0"] = f(out_closed[name]["J"] - base_j)
        out_metrics[name]["dlogloss_vs_U0"] = f(out_metrics[name]["log_loss"] - base_ll)
    return {"predictive_holdout": out_metrics, "matched_closed_loop": out_closed}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=4)
    ap.add_argument("--sections", nargs="*", default=["s1", "s2", "s3", "s4", "s5", "s6"])
    args = ap.parse_args()
    seeds = list(range(args.seeds))
    t_all = time.time()
    out = {}
    for sec, fn in (("s1", s1_replay_tracking), ("s2", s2_neg_dose), ("s3", s3_u3_alpha),
                    ("s4", s4_label_noise), ("s5", s5_violation_control),
                    ("s6", s6_predictive_transfer)):
        if sec in args.sections:
            t0 = time.time()
            out[f"{sec}_replay_tracking" if sec == "s1" else
                f"{sec}_neg_dose" if sec == "s2" else
                f"{sec}_u3_alpha" if sec == "s3" else
                f"{sec}_label_noise" if sec == "s4" else
                f"{sec}_violation_control" if sec == "s5" else
                f"{sec}_predictive_transfer"] = fn(seeds)
            print(f"{sec} done {time.time()-t0:.0f}s")

    try:
        root = Path(__file__).resolve().parent.parent.parent
        commit = subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], cwd=root).decode().strip()
        branch = subprocess.check_output(["git", "rev-parse", "--abbrev-ref", "HEAD"], cwd=root).decode().strip()
    except Exception:
        commit, branch = None, None
    payload = {"config": {"seeds": args.seeds, "replay_L": REPLAY_L, "cp_t": CP_T,
                          "ials": vars(IALS_CFG), "planner": {k: v for k, v in vars(PLANNER_CFG).items()
                                                              if not callable(v)}},
               "git": {"commit": commit, "branch": branch},
               "results": out, "runtime_s": time.time() - t_all}
    out_dir = Path(os.environ.get("MFMDP_OUTPUT_ROOT", "./outputs")) / "h6"
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / "foldin_ablation.json"
    path.write_text(json.dumps(payload, indent=2))
    print(f"-> {path} ({time.time()-t_all:.0f}s total)")


if __name__ == "__main__":
    main()
