"""H14 evaluation: run policies in the TRUE Env-F, paired across seeds/users.

Two policy styles:
- true-state policies (behavior logger, oracle) — callables of (t, s, alive, step);
- learned rep policies — ModelPolicy over a rep's world model with explicit
  reset/act/observe (they never see the true (t, s)).

Multiprocessing over user chunks; per-user discounted returns collected and
summarized with paired contrasts across seeds.
"""

from __future__ import annotations

import numpy as np

from mf_mdp.envs.env_f import EnvF, EnvFConfig
from mf_mdp.h14.reps import Rep
from mf_mdp.h14.world import WorldModel
from mf_mdp.h14.planning import ModelPolicy, TrueStatePolicy

WORKER: dict = {}


def init_worker_wm(env_cfg_dict, kind, kwargs, wm_nocat, ials_A0):
    """Pool initializer: rebuild the catalog + world model inside the worker."""
    try:
        import torch
        torch.set_num_threads(1)
    except ImportError:
        pass
    env = EnvF(EnvFConfig(**env_cfg_dict))
    wm = wm_nocat
    wm.E = env.V.astype(np.float32)
    wm.q = env.q
    wm.cat = env.cat
    WORKER.clear()
    WORKER.update({"env": env, "kind": kind, "kwargs": kwargs,
                   "ials_A0": ials_A0, "wm": wm})


def init_worker_true(env_cfg_dict, kind, kwargs):
    env = EnvF(EnvFConfig(**env_cfg_dict))
    WORKER.clear()
    WORKER.update({"env": env, "kind": kind, "kwargs": kwargs})


def run_learned_chunk(args) -> list[float]:
    """Run episodes for a chunk of users under one (world model, policy kind)."""
    wm: WorldModel = WORKER["wm"]
    policy_kind = WORKER["kind"]
    policy = ModelPolicy(wm, kind=policy_kind, **WORKER.get("kwargs", {}))
    env = WORKER["env"]
    (t0, s0, prefixes, n_episodes, seed) = args
    rng = np.random.default_rng(seed)
    cat, V = env.cat, env.V
    ials_A0 = WORKER["ials_A0"]
    returns = []
    for u in range(len(t0)):
        for ep in range(n_episodes):
            # burn-in prefix is the same for all episodes of a user (shared history)
            items_p, cats_p, y_p, dt_p = prefixes[u]
            st = wm.rep.init_state(items_p, cats_p, y_p, dt_p, V, ials_A0)
            t, s = t0[u].copy(), s0[u].copy()
            tb = t0[u].copy()
            total, alive = 0.0, True
            for step in range(env.cfg.horizon):
                if not alive:
                    break
                a = policy.act(st, rng)
                r, term, s, t, engaged, dt = env.step(t[None, :], s[None, :],
                                                      np.array([a]), rng,
                                                      tb[None, :])
                s, t = s[0], t[0]
                total += (env.cfg.gamma ** step) * float(r[0])
                alive = not bool(term[0])
                # belief update with the OBSERVED gap (time is observable)
                st = wm.rep.transition(st, int(a), int(cat[a]), bool(engaged[0]),
                                       float(dt[0]), V)
            returns.append(total)
    return returns


def run_true_chunk(args) -> list[float]:
    """True-state policy (oracle / logger-quality reference) for a user chunk."""
    env = WORKER["env"]
    kind = WORKER["kind"]
    pol = TrueStatePolicy(env, kind=kind, **WORKER.get("kwargs", {}))
    (t0, s0, _prefixes, n_episodes, seed) = args
    rng = np.random.default_rng(seed)
    returns = []
    for u in range(len(t0)):
        for ep in range(n_episodes):
            total = env.rollout(
                lambda t, s, tb, alive, step: pol.act(t[0], s[0], tb[0]),
                t0[u][None, :].copy(), s0[u][None, :].copy(), rng)
            returns.append(float(total[0]))
    return returns


def summarize(returns_per_seed: dict[int, np.ndarray]) -> dict:
    """returns_per_seed: seed -> array (n_users * n_episodes,)."""
    seeds = sorted(returns_per_seed)
    per_seed_mean = {int(sd): float(np.mean(returns_per_seed[sd])) for sd in seeds}
    arr = np.vstack([returns_per_seed[sd] for sd in seeds])  # (S, M)
    mean = float(arr.mean())
    # CI over seed means (paired structure lives in per-user contrasts elsewhere)
    sd_means = arr.mean(axis=1)
    se = float(sd_means.std(ddof=1) / np.sqrt(len(seeds))) if len(seeds) > 1 else 0.0
    return {"mean": mean, "se_over_seeds": se, "per_seed_mean": per_seed_mean,
            "n": int(arr.size)}


def paired_contrast(a: dict[int, np.ndarray], b: dict[int, np.ndarray]) -> dict:
    """Paired diff per user-episode across seeds: a - b (same ordering)."""
    seeds = sorted(set(a) & set(b))
    diffs = []
    for sd in seeds:
        x, y = a[sd], b[sd]
        m = min(len(x), len(y))
        diffs.append((x[:m] - y[:m]).mean())
    d = np.asarray(diffs)
    return {"seeds": seeds, "diff_per_seed": d.tolist(),
            "mean": float(d.mean()) if len(d) else 0.0,
            "ci95": [float(d.mean() - 1.96 * d.std(ddof=1) / np.sqrt(len(d))),
                     float(d.mean() + 1.96 * d.std(ddof=1) / np.sqrt(len(d)))]
            if len(d) > 1 else [0.0, 0.0]}
