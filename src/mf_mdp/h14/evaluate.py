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
_TORCH = None


def _gpu_env():
    """Per-process CUDA cache: torch module + resident catalog tensors."""
    global _TORCH
    if _TORCH is None:
        try:
            import torch
            if not torch.cuda.is_available():
                return None
            _TORCH = torch
        except Exception:
            return None
    return _TORCH


def _make_gpu_mm(wm):
    """(N,d)@(d,k) accelerator for single-state scans (planK hot loops)."""
    torch = _gpu_env()
    if torch is None:
        return None
    E_t = torch.from_numpy(np.ascontiguousarray(wm.fmap.E32)).to("cuda")

    def mm(A32: np.ndarray, B: np.ndarray) -> np.ndarray:
        Bt = torch.from_numpy(np.ascontiguousarray(B, dtype=np.float32)).to("cuda")
        return (E_t @ Bt).cpu().numpy()

    return mm


def _gpu_step(wm, states, idx, kind: str, l: int):
    """Full policy step on the GPU for a block of alive users.

    Returns (acts, plan1_data): acts (B,) chosen items; plan1_data None for
    greedy, else (cands (l,B), p_c (l,B), R_c (l,B), h_c (l,B)) for the
    per-user lookahead (cheap CPU work on candidates only).
    """
    torch = _TORCH
    B = len(idx)
    rep = wm.rep
    ws = (wm.resp_w, wm.rew_w, wm.haz_w)
    e3 = np.stack([wm.fmap._e_coeff(w, states[u]) for u in idx for w in ws], axis=1)
    E3 = torch.from_numpy(np.ascontiguousarray(e3.reshape(-1, 3 * B), dtype=np.float32)).to("cuda")
    S = wm._gpu_E @ E3  # (N, 3B)
    N = S.shape[0]
    S3 = S.view(N, B, 3)
    q3 = torch.tensor([w[wm.fmap.slices["q"]][0] for w in ws], device="cuda")
    S3 += wm._gpu_q.view(N, 1, 1) * q3.view(1, 1, 3)
    c3 = None
    if rep.use_fat or rep.use_rec:
        c3 = torch.stack([torch.tensor(w[wm.fmap.slices["cat"]], device="cuda")
                          for w in ws], dim=1)  # (2, 3)
        cf = torch.stack([torch.from_numpy(
            np.ascontiguousarray(wm.fmap._cat_feats(states[u]).astype(np.float32)))
            for u in idx]).to("cuda")  # (B, C, 2)
        g = cf[:, wm._gpu_cat, :]  # (B, N, 2)
        S3 += (g @ c3).permute(1, 0, 2)  # (N, B, 3)
        del g, cf
    if rep.use_gru:
        z3 = torch.tensor([float(w[wm.fmap.slices["z"]] @ states[u].gru.z)
                           for u in idx for w in ws], device="cuda").view(B, 3)
        S3 += z3.view(1, B, 3)
    S3 += torch.tensor([wm.resp_b, wm.rew_b, wm.haz_b], device="cuda").view(1, 1, 3)
    p = torch.sigmoid(S3[..., 0])
    R = S3[..., 1]
    h = torch.sigmoid(S3[..., 2])
    rbar = p * R
    if kind == "greedy":
        acts = rbar.argmax(dim=0)
        return acts.cpu().numpy(), None
    vals, cand = torch.topk(rbar, min(l, N), dim=0)  # (l, B)
    ar = torch.arange(B, device="cuda")
    p_c = p[cand, ar].cpu().numpy()
    R_c = R[cand, ar].cpu().numpy()
    h_c = h[cand, ar].cpu().numpy()
    return cand.cpu().numpy(), (cand.cpu().numpy(), p_c, R_c, h_c)


def _plan1_user_cands(wm: WorldModel, st, cands: np.ndarray, p_c: np.ndarray,
                      R_c: np.ndarray, h_c: np.ndarray, gamma: float) -> int:
    """plan1 from PRESELECTED candidates (GPU top-k) with pool leaves."""
    best_v, best_a = -np.inf, int(cands[0])
    for j, a in enumerate(cands):
        pa, ra, ha = float(p_c[j]), float(R_c[j]), float(h_c[j])
        q = pa * ra
        cont = gamma * (1.0 - ha)
        if cont > 1e-9:
            leaf = 0.0
            for y in (0, 1):
                py = pa if y == 1 else 1.0 - pa
                if py < 1e-9:
                    continue
                s2 = wm.transition(st, int(a), y == 1)
                rbar2 = wm.p_items(s2, cands) * wm.R_items(s2, cands)
                leaf += py * float(rbar2.max())
            q += cont * leaf
        if q > best_v:
            best_v, best_a = q, int(a)
    return best_a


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
    wm._gpu_mm_fn = _make_gpu_mm(wm)
    torch = _gpu_env()
    if torch is not None:
        wm._gpu_E = torch.from_numpy(np.ascontiguousarray(wm.fmap.E32)).to("cuda")
        wm._gpu_q = torch.from_numpy(np.ascontiguousarray(wm.q.astype(np.float32))).to("cuda")
        wm._gpu_cat = torch.from_numpy(np.ascontiguousarray(wm.cat)).cuda().long()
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
    if policy_kind in ("greedy", "plan1"):
        return run_learned_chunk_batched(args)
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


def _sig(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(x, -30, 30)))


def _batched_triple_scan(wm: WorldModel, states: list, idx: np.ndarray) -> np.ndarray:
    """(N, 3*len(idx)) linear scores for the alive users' current states —
    ONE GEMM pass over the catalog (bandwidth-bound hot path)."""
    cols = []
    for u in idx:
        st = states[u]
        e3 = np.stack([wm.fmap._e_coeff(w, st)
                       for w in (wm.resp_w, wm.rew_w, wm.haz_w)], axis=1)
        cols.append(e3)
    E3 = np.concatenate(cols, axis=1).astype(wm.fmap.E32.dtype)  # (d, 3B')
    S = wm._fast_mm(wm.fmap.E32, E3)  # (N, 3B') — GPU GEMM when available
    q3 = np.array([wm.resp_w[wm.fmap.slices["q"]][0],
                   wm.rew_w[wm.fmap.slices["q"]][0],
                   wm.haz_w[wm.fmap.slices["q"]][0]])
    S += wm.q[:, None] * np.tile(q3, len(idx))[None, :]
    c3 = np.stack([w[wm.fmap.slices["cat"]] for w in (wm.resp_w, wm.rew_w, wm.haz_w)],
                  axis=1) if (wm.rep.use_fat or wm.rep.use_rec) else None
    for j, u in enumerate(idx):
        if c3 is not None:
            cf = wm.fmap._cat_feats(states[u])
            if cf is not None:
                S[:, 3 * j:3 * j + 3] += cf[wm.cat] @ c3
        if wm.rep.use_gru:
            z3 = np.array([float(w[wm.fmap.slices["z"]] @ states[u].gru.z)
                           for w in (wm.resp_w, wm.rew_w, wm.haz_w)])
            S[:, 3 * j:3 * j + 3] += z3[None, :]
    S += np.tile(np.array([wm.resp_b, wm.rew_b, wm.haz_b]), len(idx))[None, :]
    return S


def _plan1_user(wm: WorldModel, st, p: np.ndarray, R: np.ndarray,
                h: np.ndarray, l: int, gamma: float) -> int:
    """plan1 action from PRECOMPUTED per-user catalog scores; pool leaves via
    row features (cheap) — no per-candidate catalog rescan."""
    rbar = p * R
    l = min(l, len(rbar))
    cands = np.argpartition(rbar, -l)[-l:]
    best_v, best_a = -np.inf, int(cands[0])
    for a in cands:
        pa, ra, ha = float(p[a]), float(R[a]), float(h[a])
        q = pa * ra
        cont = gamma * (1.0 - ha)
        if cont > 1e-9:
            leaf = 0.0
            for y in (0, 1):
                py = pa if y == 1 else 1.0 - pa
                if py < 1e-9:
                    continue
                s2 = wm.transition(st, int(a), y == 1)
                rbar2 = wm.p_items(s2, cands) * wm.R_items(s2, cands)
                leaf += py * float(rbar2.max())
            q += cont * leaf
        if q > best_v:
            best_v, best_a = q, int(a)
    return best_a


def run_learned_chunk_batched(args) -> list[float]:
    """Lockstep batched evaluation of greedy / plan1 for a chunk of users.

    The chunk is processed in sub-blocks of BLOCK users: per step, ONE
    (N x d)@(d x 3B') GEMM scores all alive users of the block (the
    sequential path re-read the 25 MB catalog for every user — the flagship
    bottleneck). Sub-blocking caps the score matrix at N*3*BLOCK*4 bytes
    (307 MB at N=200k; an uncapped full chunk was 12 GB and got OOM-killed).
    Env stepping stays per-user with a dedicated Generator per (user,
    episode) so episode realizations are reproducible.
    """
    wm: WorldModel = WORKER["wm"]
    kind = WORKER["kind"]
    kwargs = WORKER.get("kwargs", {})
    env = WORKER["env"]
    ials_A0 = WORKER["ials_A0"]
    (t0, s0, prefixes, n_episodes, seed) = args
    B_total = len(t0)
    H = env.cfg.horizon
    gamma = env.cfg.gamma
    cat, V = env.cat, env.V
    l = int(kwargs.get("l", 64))
    BLOCK = 128
    returns: list[float] = []
    for b0 in range(0, B_total, BLOCK):
        b1 = min(b0 + BLOCK, B_total)
        B = b1 - b0
        for ep in range(n_episodes):
            states = [wm.rep.init_state(*prefixes[u], V, ials_A0)
                      for u in range(b0, b1)]
            t = t0[b0:b1].copy()
            s = s0[b0:b1].copy()
            tb = t0[b0:b1].copy()
            alive = np.ones(B, dtype=bool)
            totals = np.zeros(B)
            rngs = [np.random.default_rng(seed + 1009 * u + 7919 * ep)
                    for u in range(b0, b1)]
            for step in range(H):
                idx = np.flatnonzero(alive)
                if idx.size == 0:
                    break
                if getattr(wm, "_gpu_E", None) is not None:
                    acts, p1 = _gpu_step(wm, states, idx, kind, l)
                    if kind == "plan1":
                        acts = np.array([
                            _plan1_user_cands(wm, states[int(idx[j])],
                                              p1[0][:, j], p1[1][:, j],
                                              p1[2][:, j], p1[3][:, j], gamma)
                            for j in range(idx.size)])
                else:
                    S = _batched_triple_scan(wm, states, idx)  # (N, 3B')
                    S3 = S.reshape(S.shape[0], idx.size, 3)
                    p_all = _sig(S3[..., 0])
                    R_all = S3[..., 1]
                    h_all = _sig(S3[..., 2])
                    if kind == "greedy":
                        acts = np.argmax(p_all * R_all, axis=0)
                    else:
                        acts = np.array([
                            _plan1_user(wm, states[idx[j]], p_all[:, j], R_all[:, j],
                                        h_all[:, j], l, gamma)
                            for j in range(idx.size)])
                for jj in range(idx.size):
                    j = int(idx[jj])
                    a = int(acts[jj])
                    r, term, s2, t2, eng, dt = env.step(
                        t[j][None, :], s[j][None, :], np.array([a]), rngs[j],
                        tb[j][None, :])
                    s[j] = s2[0]
                    t[j] = t2[0]
                    totals[j] += (gamma ** step) * float(r[0])
                    if bool(term[0]):
                        alive[j] = False
                    else:
                        states[j] = wm.rep.transition(
                            states[j], a, int(cat[a]), bool(eng[0]),
                            float(dt[0]), V)
            returns.extend(totals.tolist())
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
