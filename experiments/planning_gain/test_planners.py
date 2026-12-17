import itertools
import numpy as np
import pytest

from mf_mdp.mdp import MFState
from planners import Catalog, RewardConfig, transition, greedy, beam_search, mcts


@pytest.mark.parametrize("mode", ["unit", "matched"])
def test_transition_and_vectorized_reward_match_direct_recomputation(mode):
    V = np.random.default_rng(42).normal(size=(9, 4))
    alpha, reg = 5., .3
    c, p = np.ones(9), np.zeros(9)
    c[:2], p[:2] = 1 + alpha, 1
    A = V.T @ (c[:, None] * V) + reg * np.eye(4)
    b = V.T @ (c * p)
    state = MFState(np.linalg.inv(A), np.linalg.solve(A, b), (0, 1))
    cfg = RewardConfig(transition=mode, alpha=alpha)
    delta, kappa = cfg.update_weights
    child = transition(state, V[3], 3, cfg)
    expected_A, expected_b = A + delta * np.outer(V[3], V[3]), b + kappa * V[3]
    np.testing.assert_allclose(child.P, np.linalg.inv(expected_A), atol=1e-12)
    np.testing.assert_allclose(child.u, np.linalg.solve(expected_A, expected_b), atol=1e-12)
    catalog = Catalog(V, np.arange(9), state)
    for sim, timing in itertools.product(("dot", "cos"), ("pre", "post")):
        config = RewardConfig(sim, mode, alpha, .7, timing)
        u = state.u if timing == "pre" else child.u
        relevance = u @ V[3]
        if sim == "cos": relevance /= np.linalg.norm(u) * np.linalg.norm(V[3])
        expected = relevance + .7 / (1 + abs((child.u-state.u) @ V[3]))
        np.testing.assert_allclose(catalog.values(state, np.array([3]), config)[0], expected, atol=1e-12)


def test_full_width_beam_matches_exhaustive_trajectory_objective():
    V = np.random.default_rng(12).normal(size=(5, 3))
    state = MFState(np.eye(3), np.array([.2, -.3, .7]), ())
    cfg = RewardConfig(alpha=2., eta=.1)
    catalog = Catalog(V, np.arange(5), state)
    values = []
    for path in itertools.permutations(range(5), 3):
        node, total = state, 0.
        for j, item in enumerate(path):
            total += .8 ** j * catalog.values(node, np.array([item]), cfg)[0]
            node = transition(node, V[item], item, cfg)
        values.append((total, path))
    expected = sorted(values, key=lambda r: (-r[0], r[1]))[0]
    ranking, diag = beam_search(catalog, state, cfg, 100, 5, 3, .8)
    assert tuple(ranking) == expected[1]
    np.testing.assert_allclose(diag["objective"], expected[0], atol=1e-12)
    one, _ = mcts(catalog, state, cfg, simulations=20, width=5, horizon=1)
    assert one == greedy(catalog, state, cfg, horizon=1, width=5)[0]
    one_path, one_diag = mcts(catalog, state, cfg, simulations=1, width=5, horizon=3, gamma=.8)
    greedy_path, greedy_value = greedy(catalog, state, cfg, horizon=3, width=5, gamma=.8)
    assert one_path == greedy_path
    np.testing.assert_allclose(one_diag["root_best_q"] * one_diag["reward_scale"], greedy_value, atol=1e-12)
    searched, diagnostic = mcts(catalog, state, cfg, simulations=200, width=5, horizon=3)
    assert len(searched) == len(set(searched)) == 3
    assert diagnostic["root_visits"] == 200
