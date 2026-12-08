"""H14 tests: aliasing math, transitions, scoring consistency, policy smoke."""

from __future__ import annotations

import numpy as np
import pytest

from mf_mdp.envs.env_f import EnvF, EnvFConfig
from mf_mdp.h14.reps import Rep, MFStateData, FatigueState, GRUState, RecencyState
from mf_mdp.h14.world import FeatureMap, WorldModel, assemble_features
from mf_mdp.h14.planning import ModelPolicy, TrueStatePolicy
from mf_mdp.h14.aliasing import find_aliasing_pairs

try:
    import torch as _torch  # noqa: F401
    TORCH_OK = True
except ImportError:
    TORCH_OK = False


@pytest.fixture(scope="module")
def env():
    return EnvF(EnvFConfig(n_items=2000, n_categories=10, dim=16, horizon=8,
                           sat_beta=1.2, sat_kappa=0.15, seed=7))


# ---------------------------------------------------------------- Env-F

def test_env_f_satiation_suppresses_engagement(env):
    t = np.full((1, 10), 0.1)
    t[0, 3] = 0.5
    item_c3 = int(np.flatnonzero(env.cat == 3)[0])
    s_low = np.zeros((1, 10))
    s_high = np.zeros((1, 10))
    s_high[0, 3] = 2.0
    p_low = env.engagement_prob(t, s_low, np.array([item_c3]))[0]
    p_high = env.engagement_prob(t, s_high, np.array([item_c3]))[0]
    assert p_high < p_low * 0.5


def test_env_f_stationary_arm_ignores_satiation():
    e0 = EnvF(EnvFConfig(n_items=500, n_categories=5, dim=8, sat_beta=0.0,
                         sat_kappa=0.0, seed=1))
    e1 = EnvF(EnvFConfig(n_items=500, n_categories=5, dim=8, sat_beta=0.0,
                         sat_kappa=0.0, seed=1))
    t = np.full((1, 5), 0.2)
    s = np.zeros((1, 5))
    s[0, 1] = 3.0
    item = int(np.flatnonzero(e0.cat == 1)[0])
    p_sat = e0.engagement_prob(t, s, np.array([item]))[0]
    p_zero = e0.engagement_prob(t, np.zeros((1, 5)), np.array([item]))[0]
    assert abs(p_sat - p_zero) < 1e-12


def test_env_f_reward_and_boost():
    env = EnvF(EnvFConfig(n_items=500, n_categories=5, dim=8, sat_beta=1.0,
                          sat_kappa=0.5, rec_tau=10.0, dt_sigma=0.0, obs_noise=0.0,
                          seed=3))
    t = np.full((1, 5), 0.2)
    t[0, 2] = 0.5
    s = np.zeros((1, 5))
    item = int(np.flatnonzero(env.cat == 2)[0])
    rng = np.random.default_rng(0)
    r, term, s2, t2, eng, dt = env.step(t, s, np.array([item]), rng)
    if eng[0]:
        assert s2[0, 2] == pytest.approx(1.0)
        assert r[0] == pytest.approx(env.q[item] * 0.5)


# ---------------------------------------------------------------- aliasing (Prop 1)

def test_mf_posterior_is_order_invariant(env):
    """Prop 1: permuted histories with the same engaged multiset -> identical (P, u)."""
    rng = np.random.default_rng(0)
    items = np.array([0, 5, 9, 12, 20, 33])
    cats = env.cat[items]
    y = np.array([1, 1, 0, 1, 0, 1])  # skips are NOT folded in
    dt = np.abs(rng.normal(1.0, 0.3, len(items)))
    A0 = np.eye(16)
    rep = Rep("mf", ials_alpha=1.0)
    st1 = rep.init_state(items, cats, y, dt, env.V, A0)
    perm = [3, 0, 5, 2, 1, 4]
    st2 = rep.init_state(items[perm], cats[perm], y[perm], dt[perm], env.V, A0)
    assert np.allclose(st1.mf.P, st2.mf.P, atol=1e-10)
    assert np.allclose(st1.mf.u, st2.mf.u, atol=1e-10)


def test_mf_transition_equals_exact_resolve(env):
    """fold_in_general(alpha, 1+alpha) must equal the exact re-solve."""
    rng = np.random.default_rng(1)
    items = np.array([1, 7, 14, 55, 90])
    cats = env.cat[items]
    y = np.ones(len(items), dtype=int)
    dt = np.abs(rng.normal(1.0, 0.3, len(items)))
    A0 = 2.0 * np.eye(16)
    rep = Rep("mf", ials_alpha=1.0)
    st = rep.init_state(items, cats, y, dt, env.V, A0)
    new_item = 111
    st2 = rep.transition(st, int(new_item), int(env.cat[new_item]), True, 1.0, env.V)
    st3 = rep.init_state(np.append(items, new_item), np.append(cats, env.cat[new_item]),
                         np.append(y, 1), np.append(dt, 1.0), env.V, A0)
    assert np.allclose(st2.mf.u, st3.mf.u, atol=1e-9)
    assert np.allclose(st2.mf.P, st3.mf.P, atol=1e-9)


def test_mf_skip_is_self_loop(env):
    rep = Rep("mf")
    items = np.array([3, 4])
    cats = env.cat[items]
    y = np.array([1, 1])
    dt = np.array([1.0, 1.0])
    st = rep.init_state(items, cats, y, dt, env.V, np.eye(16))
    st2 = rep.transition(st, 77, int(env.cat[77]), False, 1.0, env.V)
    assert st2.mf is st.mf  # shared reference: no update happened


# ---------------------------------------------------------------- fatigue

def test_fatigue_transition_math():
    rep = Rep("mf_fatigue", n_categories=4, tau_hat=2.0, max_age=10.0)
    fat = FatigueState(np.zeros(4), np.full(4, 10.0))
    fat = rep._fat_update(fat, 2, True, 1.0)
    # counts decayed by exp(-1/2) then boosted at cat 2
    assert fat.counts[2] == pytest.approx(1.0)
    assert fat.counts[1] == pytest.approx(0.0)
    assert fat.t_since[2] == 0.0
    fat = rep._fat_update(fat, 2, False, 1.0)
    assert fat.counts[2] == pytest.approx(np.exp(-0.5))
    assert fat.t_since[2] == pytest.approx(1.0)
    assert fat.t_since[0] == 10.0  # clipped at max_age


def test_recency_aggregate():
    rep = Rep("mf_recency", n_categories=3, recency_k=4, max_age=10.0)
    rec = RecencyState(np.zeros((4, 3)), np.full((4, 3), np.inf))
    for c, d in [(0, 1.0), (1, 1.0), (0, 1.0), (2, 1.0)]:
        rec = rep._rec_update(rec, c, d)
    agg = rep.recency_aggregate(rec)
    # window holds events (0,1,0,2) oldest->newest with weights (.25,.5,.75,1.0)
    assert agg.counts[2] == pytest.approx(1.0)
    assert agg.counts[0] == pytest.approx(1.0)   # 0.25 + 0.75
    assert agg.counts[1] == pytest.approx(0.5)
    assert agg.t_since[2] == 0.0
    assert agg.t_since[0] == pytest.approx(1.0)
    assert agg.t_since[1] == pytest.approx(2.0)


# ---------------------------------------------------------------- scoring consistency

def _tiny_world(rep_kind, env, torch_ok=False):
    from mf_mdp.h14.world import GRUCellWrapper
    rng = np.random.default_rng(0)
    n, d, C = env.cfg.n_items, env.cfg.dim, env.cfg.n_categories
    E = env.V
    q = env.q
    cat = env.cat
    cell = None
    if "gru" in rep_kind:
        if not torch_ok:
            pytest.skip("torch missing")
        cell = GRUCellWrapper(d, hidden=d, seed=0)
    rep = Rep(rep_kind, n_categories=C, tau_hat=2.0, gru_cell=cell)
    fmap = FeatureMap(rep, d, q)
    fmap.E32 = E.astype(np.float32)
    w = rng.normal(0, 0.1, fmap.size)
    wm = WorldModel(rep=rep, fmap=fmap, resp_w=w, resp_b=0.1,
                    rew_w=rng.normal(0, 0.1, fmap.size), rew_b=0.0,
                    haz_w=rng.normal(0, 0.1, fmap.size), haz_b=-1.0,
                    E=E, q=q, cat=cat, dt_plan=1.0)
    return wm


def test_catalog_scores_match_row_scores(env):
    """Fast catalog scoring must equal per-row features @ w + b for every rep."""
    kinds = ["mf", "mf_recency", "mf_fatigue"] + (["mf_gru", "gru_only"] if TORCH_OK else [])
    rng = np.random.default_rng(3)
    items = np.array([0, 11, 22, 33, 44])
    cats = env.cat[items]
    y = np.array([1, 0, 1, 1, 0])
    dt = np.abs(rng.normal(1.0, 0.3, len(items)))
    A0 = np.eye(env.cfg.dim)
    for kind in kinds:
        wm = _tiny_world(kind, env, torch_ok=TORCH_OK)
        st = wm.rep.init_state(items, cats, y, dt, env.V, A0)
        items_all = np.arange(env.cfg.n_items)
        z_fast = wm.fmap.catalog_scores(st, wm.resp_w, wm.resp_b, env.V, env.cat)
        X = wm.fmap.rows(st, items_all, env.V, env.cat)
        z_rows = X @ wm.resp_w + wm.resp_b
        assert np.allclose(z_fast, z_rows, atol=1e-4), kind


# ---------------------------------------------------------------- policies smoke

def test_model_policies_smoke(env):
    wm = _tiny_world("mf_fatigue", env)
    rng = np.random.default_rng(0)
    items = np.array([2, 8, 21])
    cats = env.cat[items]
    y = np.array([1, 1, 0])
    dt = np.array([1.0, 1.2, 0.8])
    st = wm.rep.init_state(items, cats, y, dt, env.V, np.eye(env.cfg.dim))
    for kind in ("greedy", "plan1", "planK"):
        pol = ModelPolicy(wm, kind=kind, l=16, nsim=16, depth=4)
        a = pol.act(st, rng)
        assert 0 <= a < env.cfg.n_items


def test_true_policy_smoke(env):
    pol = TrueStatePolicy(env, kind="greedy")
    t = env.sample_taste(1, np.random.default_rng(0))
    s = env.zero_satiation(1)
    a = pol.act(t[0], s[0])
    assert 0 <= a < env.cfg.n_items


# ---------------------------------------------------------------- aliasing pairs

def test_aliasing_pair_finder():
    U = np.eye(4)[[0, 0, 1, 2]]  # users 0 and 1 identical
    S = np.array([[0.0, 1.0], [0.0, 3.0], [2.0, 0.0], [0.0, 0.5]])
    pairs = find_aliasing_pairs(U, S, cos_eps=1e-6, sat_min_gap=0.5)
    assert len(pairs) == 1
    assert set(pairs[0]) == {0, 1}


# ---------------------------------------------------------------- data assembly

def test_assemble_features_shapes(env):
    rng = np.random.default_rng(5)
    n_users, H = 6, 7
    trajs = {
        "items": rng.integers(0, env.cfg.n_items, n_users * H),
        "cats": env.cat[rng.integers(0, env.cfg.n_items, n_users * H)],
        "y": rng.integers(0, 2, n_users * H).astype(float),
        "dt": np.abs(rng.normal(1, 0.3, n_users * H)),
        "r": rng.uniform(0, 1, n_users * H),
        "term": (rng.random(n_users * H) < 0.1).astype(float),
        "lengths": np.full(n_users, H),
        "offsets": np.arange(0, n_users * H, H),
        "users": np.arange(n_users),
        "E": env.V,
        "q": env.q,
        "n_categories": env.cfg.n_categories,
    }
    trajs["cats"] = env.cat[trajs["items"]]
    rep = Rep("mf_fatigue", n_categories=env.cfg.n_categories, tau_hat=2.0)
    X, y, r, term, dt, usr = assemble_features(rep, trajs, env.V, env.cat,
                                               np.eye(env.cfg.dim))
    fmap = FeatureMap(rep, env.cfg.dim, env.q)
    assert X.shape == (n_users * H, fmap.size)
    assert len(y) == n_users * H


@pytest.mark.skipif(not TORCH_OK, reason="torch missing")
def test_gru_wrapper_shapes_and_fit(env):
    from mf_mdp.h14.world import GRUCellWrapper
    rng = np.random.default_rng(9)
    d, H, n_users = env.cfg.dim, 6, 32
    trajs = {
        "items": rng.integers(0, env.cfg.n_items, n_users * H),
        "cats": np.zeros(n_users * H, dtype=int),
        "y": rng.integers(0, 2, n_users * H).astype(float),
        "dt": np.abs(rng.normal(1, 0.3, n_users * H)),
        "r": rng.uniform(0, 1, n_users * H),
        "term": np.zeros(n_users * H),
        "lengths": np.full(n_users, H),
        "offsets": np.arange(0, n_users * H, H),
        "users": np.arange(n_users),
        "E": env.V.astype(np.float32),
        "q": env.q,
        "n_categories": env.cfg.n_categories,
    }
    cell = GRUCellWrapper(d, hidden=d, seed=0)
    z0 = cell.zero_state()
    z1 = cell.step(z0, env.V[0], 1.0, 1.0)
    assert z1.shape == (d,)
    cell.fit(trajs, epochs=1, batch_users=16, seed=0)
    w, b = cell.head_weights()
    assert w.shape == (d + d + 1,)
