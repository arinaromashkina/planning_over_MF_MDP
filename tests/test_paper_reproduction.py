import numpy as np
import pytest

from mf_mdp.mdp import fold_in, reward
from mf_mdp.reproduction import Catalog, SearchConfig, initial_state, search, split_events
from mf_mdp.study.metrics import ranking_metrics


@pytest.mark.parametrize("convention", ["paper", "archive_history"])
def test_state_matches_dense_objective(convention):
    V = np.random.default_rng(12).normal(size=(20, 4))
    h = np.array([0, 3, 5])
    state = initial_state(V, h, 7., .3, convention)
    confidence = np.ones(20) if convention == "paper" else np.zeros(20)
    confidence[h] = 8 if convention == "paper" else 1
    p = np.zeros(20)
    p[h] = 1
    A = V.T @ (confidence[:, None] * V) + .3 * np.eye(4)
    b = V.T @ (confidence * p)
    np.testing.assert_allclose(state.u, np.linalg.solve(A, b), atol=1e-12)
    np.testing.assert_allclose(state.P @ A, np.eye(4), atol=1e-12)


@pytest.mark.parametrize("sim", ["dot", "cos"])
@pytest.mark.parametrize("timing", ["pre", "post"])
def test_vectorized_reward_matches_independent_fold_in(sim, timing):
    V = np.random.default_rng(3).normal(size=(15, 5))
    state = initial_state(V, np.arange(3), 40., .1, "paper")
    catalog = Catalog(V)
    items = catalog.available(state)
    expected = []
    for item in items:
        _, post, delta = fold_in(state, V[item])
        expected.append(reward(state.u if timing == "pre" else post, V[item], delta, .1, sim))
    np.testing.assert_allclose(catalog.values(state, items, sim, .1, timing), expected, atol=1e-12)


def test_gts_preserves_entire_timestamp_groups():
    events = np.array([[u, t, t] for t in range(10) for u in range(3)])
    split = split_events(events, "gts")
    t1, t2 = split.metadata["train_cutoff"], split.metadata["valid_cutoff"]
    assert set(split.train[:, 1]) == set(range(t1 + 1))
    assert all(min(v) > t1 and max(v) <= t2 for v in split.valid.values())
    assert all(min(v) > t2 for v in split.test.values())


def test_lln_split_is_disjoint_and_keeps_stable_timestamp_ties():
    events = np.array([[0, i, 1] for i in range(8)])
    split = split_events(events, "lln", 2)
    assert split.histories[0].tolist() == [0, 1, 2, 3]
    assert split.valid[0].tolist() == [4, 5]
    assert split.test[0].tolist() == [6, 7]


def test_horizon_one_uses_no_terminal_bootstrap():
    V = np.random.default_rng(13).normal(size=(10, 4))
    state = initial_state(V, np.arange(2), 4, .1, "paper")
    catalog = Catalog(V)
    items = catalog.available(state)
    best = int(items[np.argmax(catalog.values(state, items, "cos", .1))])
    recs, stats = search(catalog, state, SearchConfig(simulations=100, width=20, horizon=1))
    assert recs == [best]
    assert stats["root_visits"] == 100
    assert stats["max_depth"] == stats["searched_length"] == 1


def test_tree_excludes_consumed_duplicates_and_exhausted_catalog():
    V = np.random.default_rng(22).normal(size=(9, 3))
    state = initial_state(V, np.arange(3), 2, .5, "archive_history")
    ranking, stats = search(Catalog(V), state, SearchConfig(horizon=10, simulations=50, width=4))
    assert len(ranking) == len(set(ranking)) == 6
    assert not set(ranking) & set(state.consumed)
    assert stats["root_visits"] == 50


def test_recall_uses_full_target_set_for_gts():
    result = ranking_metrics(list(range(10)), set(range(20)))
    assert result["recall"] == .5
    assert result["ndcg"] == 1.
