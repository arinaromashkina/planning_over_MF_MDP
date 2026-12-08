"""H12 invariants: pools, pool-restricted episodes, merge/frontier aggregation.

Covers (design doc docs/H12_POOL_VS_SEARCH_BUDGET_DESIGN.md sec. 6):
- build_pools: mf@M == top-M root cosine; sasrec@M respects the SASRec ranking and
  the live mask; union == mf ∪ sasrec; rand deterministic per seed; full == live;
- pool_episode: every pick stays inside the pool; with pool == full it matches the
  H11 readout episode exactly (greedy); a singleton pool forces its item;
- merge: paired deltas and the frontier ordering on synthetic per-seed dicts.
"""

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "experiments" / "h6"))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "experiments" / "h11"))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "experiments" / "h12"))

import run_kuairec_foldin as e5
import run_kuairec_alignment as h11
import run_pool_budget as h12

D = 8
N_ITEMS = 30


def make_world(seed=0):
    rng = np.random.default_rng(seed)
    V = rng.normal(0, 1, (N_ITEMS, D))
    V /= np.linalg.norm(V, axis=1, keepdims=True)
    vnorm = np.linalg.norm(V, axis=1)
    A_base = e5.IALS_CFG.lam * np.eye(D) + V.T @ V
    log_pop = np.log1p(np.arange(N_ITEMS, dtype=float))
    return V, vnorm, A_base, log_pop


def make_state(V, A_base):
    st = e5.ArmState(V, e5.IALS_CFG, A_base, "U0", 0.0)
    items = np.arange(5)
    st.init_batch(0.0, items, np.ones(5, dtype=int), np.zeros(5))
    return st


# --------------------------------------------------------------------------- pools
def test_build_pools_correctness():
    V, vnorm, A_base, log_pop = make_world()
    st = make_state(V, A_base)
    live = np.ones(N_ITEMS, dtype=bool)
    live[[0, 1]] = False
    sasrec_rank = np.argsort(-np.arange(N_ITEMS, dtype=float))  # item 29 first
    pools = h12.build_pools(st.u(), V, vnorm, log_pop, live, sasrec_rank,
                            [5, 10], np.random.default_rng(0))
    assert pools["full"].sum() == N_ITEMS - 2
    # mf@5 = top-5 live by root cosine
    u = st.u()
    s = (V @ u) / vnorm / np.linalg.norm(u)
    s[~live] = -np.inf
    mf_expect = set(np.argsort(-s)[:5].tolist())
    assert set(np.flatnonzero(pools["mf@5"]).tolist()) == mf_expect
    # sasrec@5 = first 5 live items of the sasrec ranking (29, 28, 27, 26, 25)
    assert set(np.flatnonzero(pools["sasrec@5"]).tolist()) == {29, 28, 27, 26, 25}
    assert pools["union@5"].sum() == len(mf_expect | {29, 28, 27, 26, 25})
    # rand deterministic per seed
    pools2 = h12.build_pools(st.u(), V, vnorm, log_pop, live, sasrec_rank,
                             [5, 10], np.random.default_rng(0))
    assert np.array_equal(pools["rand@100"], pools2["rand@100"])


# --------------------------------------------------------------------------- episode
def _episode_inputs(seed=0):
    V, vnorm, A_base, log_pop = make_world(seed)
    cand = np.arange(20)
    cand_t = np.linspace(0, 10, len(cand))
    rng = np.random.default_rng(seed)
    cand_y = (rng.random(len(cand)) < 0.5).astype(int)
    cand_wr = rng.random(len(cand)) * 2
    consumed_pre = np.zeros(N_ITEMS, dtype=bool)
    return V, vnorm, A_base, log_pop, cand, cand_t, cand_y, cand_wr, consumed_pre


def test_pool_episode_matches_h11_when_full():
    V, vnorm, A_base, log_pop, cand, cand_t, cand_y, cand_wr, consumed_pre = \
        _episode_inputs()
    st1 = make_state(V, A_base)
    st2 = make_state(V, A_base)
    live = np.ones(N_ITEMS, dtype=bool)
    J1, wr1, _, _ = h12.pool_episode(st1, V, vnorm, log_pop, consumed_pre, cand,
                                     cand_t, cand_y, cand_wr, 10, "greedy", live)
    J2, wr2 = h11.readout_episode(st2, V, vnorm, log_pop, consumed_pre, cand,
                                  cand_t, cand_y, cand_wr, 10, "greedy")
    assert J1 == pytest.approx(J2)
    assert wr1 == pytest.approx(wr2)


def test_pool_episode_respects_pool():
    V, vnorm, A_base, log_pop, cand, cand_t, cand_y, cand_wr, consumed_pre = \
        _episode_inputs()
    st = make_state(V, A_base)
    pool = np.zeros(N_ITEMS, dtype=bool)
    pool[[7, 13]] = True
    # trace picks by checking the consumed-after-episode state via a second run
    J, wr, sec, picks = h12.pool_episode(st, V, vnorm, log_pop, consumed_pre, cand,
                                         cand_t, cand_y, cand_wr, 10, "greedy", pool)
    assert picks == 2  # only two pool items available
    # singleton pool forces its item
    st = make_state(V, A_base)
    pool1 = np.zeros(N_ITEMS, dtype=bool)
    pool1[13] = True
    J, wr, sec, picks = h12.pool_episode(st, V, vnorm, log_pop, consumed_pre, cand,
                                         cand_t, cand_y, cand_wr, 10, "greedy", pool1)
    assert picks == 1
    assert J == pytest.approx(float(cand_y[list(cand).index(13)]))


# --------------------------------------------------------------------------- merge
def test_merge_frontier_and_deltas():
    def fake_seed(seed):
        users = [10, 11, 12]
        arms = {}
        for a, base in (("greedy|full", 0.5), ("greedy|sasrec@50", 0.6),
                        ("plank100|sasrec@50", 0.61), ("plank100|full", 0.5)):
            arms[a] = {"J": [base + 0.01 * (u - 11) for u in users],
                       "wr": [0.0] * 3,
                       "sec": [0.001 if "plank" not in a else 0.1] * 3,
                       "picks": [10, 10, 10]}
        return {"seed": seed, "protocol": "lln", "eval_users": users,
                "per_user": arms, "coverage": {"sasrec@50": 0.5, "mf@50": 0.4},
                "runtime_s": 0.0}

    merged = h12.merge([fake_seed(0), fake_seed(1)], "lln")
    assert merged["n_common_users"] == 3
    d = merged["arms"]["greedy|sasrec@50"]["delta_vs_greedy|full"]
    assert d == pytest.approx(0.1)
    frontier = merged["frontier"]
    assert frontier[0]["arm"] == "greedy|full"  # cheapest first
    assert frontier[-1]["sec_per_pick"] == pytest.approx(0.01)
