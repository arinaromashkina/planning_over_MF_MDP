"""Budget accounting, chance semantics, policy gradients and independent oracles."""

import numpy as np
import pytest

from mf_mdp.planning.budget_mcts import Scheduler, search, softmax, Node, scheduler_features
from mf_mdp.envs.discrete_env import DPPolicy
from experiments.h10.common import World, CachedValue, fit_value
from experiments.h10.run_budget_scheduler import compile_policy, train_scheduler, bootstrap


class CountingWorld:
    n_actions = 2
    horizon = 4
    gamma = .5

    def __init__(self):
        self.calls = 0

    def immediate(self, state):
        return np.array([0., 1.])

    def step(self, state, action, rng):
        self.calls += 1
        return float(action), False, state


class ConstantLeaf:
    def predict(self, model, state, t):
        return 2. if t < model.horizon else 0.


@pytest.mark.parametrize("method", ["uct", "uniform", "learned"])
@pytest.mark.parametrize("budget", [1, 8, 16, 32, 64])
def test_hard_budget_counts_actual_calls(method, budget):
    world = CountingWorld()
    result = search(world, ConstantLeaf(), 0, 0, budget, np.random.default_rng(42), method, Scheduler())
    assert world.calls == result.stats["transition_calls"] == budget
    assert sum(result.stats["calls_by_depth"]) == budget
    assert result.stats["new_nodes"] <= budget + 1
    assert result.stats["max_depth"] <= world.horizon
    assert np.isfinite(result.q).all()


def test_budget_interrupt_bootstraps_and_discounts():
    world = CountingWorld()
    result = search(world, ConstantLeaf(), 0, 0, 2, np.random.default_rng(0))
    # Each root action sampled once; leaf=2, gamma=.5.
    np.testing.assert_allclose(result.q, [1., 2.])


def test_remaining_horizon_terminal_has_zero_leaf():
    world = CountingWorld()
    result = search(world, ConstantLeaf(), 0, 3, 10, np.random.default_rng(0))
    np.testing.assert_allclose(result.q, [0., 1.])
    assert result.stats["leaf_calls"] == 0
    assert result.stats["max_depth"] == 1


def test_score_gradient_against_finite_difference():
    rng = np.random.default_rng(3)
    features, base = rng.normal(size=(5, 36)), rng.normal(size=5)
    scheduler = Scheduler(rng.normal(size=36))
    choice, gradient = scheduler.choose(features, base, rng)
    numeric = []
    for i in range(36):
        delta = np.zeros(36)
        delta[i] = 1e-6
        plus = np.log(softmax(base + features @ (scheduler.weights + delta))[choice])
        minus = np.log(softmax(base + features @ (scheduler.weights - delta))[choice])
        numeric.append((plus - minus) / 2e-6)
    np.testing.assert_allclose(gradient, numeric, atol=1e-8)


def test_gumbel_sampling_matches_categorical():
    rng = np.random.default_rng(8)
    scheduler = Scheduler()
    base = np.array([0., 1., -1.])
    samples = [scheduler.choose(np.zeros((3, 36)), base, rng)[0] for _ in range(6000)]
    np.testing.assert_allclose(np.bincount(samples, minlength=3) / 6000, softmax(base), atol=.02)


def test_budget_features_and_blind_ablation():
    node = Node(0, 0, np.array([.2, .7]), np.array([1, 5]))
    kwargs = dict(node=node, immediate=np.array([.1, .2]), leaf_value=.5,
                  depth=1, horizon=6, remaining=4, allow_stop=True)
    f8, _ = scheduler_features(**kwargs, budget=8, conditioned=True)
    f64, _ = scheduler_features(**kwargs, budget=64, conditioned=True)
    assert not np.array_equal(f8, f64)
    blind8, _ = scheduler_features(**kwargs, budget=8, conditioned=False)
    blind64, _ = scheduler_features(**kwargs, budget=64, conditioned=False)
    np.testing.assert_array_equal(blind8, blind64)


def test_stop_cannot_exhaust_budget_without_progress():
    scheduler = Scheduler()
    scheduler.weights[9] = 1000  # force cutoff at each visited non-root node
    world = CountingWorld()
    result = search(world, ConstantLeaf(), 0, 0, 64, np.random.default_rng(0), "learned", scheduler)
    assert result.stats["stop_calls"] > 0
    assert world.calls == 64


def test_world_bellman_matches_existing_independent_dp():
    world = World(1004)
    policy, values = world.exact()
    dp = DPPolicy(world.env)
    np.testing.assert_allclose(values, dp.V.reshape(world.horizon + 1, 12), atol=1e-12)
    np.testing.assert_array_equal(policy, dp.pi.reshape(world.horizon, 12))
    np.testing.assert_allclose(world.exact(policy)[1], values)


def test_sampled_chance_law_matches_exact_kernel():
    world, rng = World(40000), np.random.default_rng(19)
    counts, rewards = np.zeros(12), []
    for _ in range(16000):
        reward, terminal, ns = world.step(0, 8, rng)
        rewards.append(reward)
        if not terminal:
            counts[ns] += 1
    np.testing.assert_allclose(counts / 16000, world.survive[0, 8], atol=.015)
    assert np.mean(rewards) == pytest.approx(world.expected[0, 8], abs=.01)


def test_search_reproducibility():
    w, leaf = World(1000), CachedValue(np.ones((6, 12)))
    a = search(w, leaf, 0, 0, 64, np.random.default_rng(5), "learned", Scheduler())
    b = search(w, leaf, 0, 0, 64, np.random.default_rng(5), "learned", Scheduler())
    np.testing.assert_array_equal(a.q, b.q)
    np.testing.assert_array_equal(a.score_gradient, b.score_gradient)


def test_training_uses_simulated_returns_without_dp_labels(tmp_path, monkeypatch):
    worlds = [World(1000), World(1001)]
    leaf, _ = fit_value(worlds, 100, 8)
    def forbidden(*args, **kwargs):
        raise AssertionError("training world DP must not be used")
    for w in worlds:
        monkeypatch.setattr(w, "exact", forbidden)
    scheduler, metrics = train_scheduler(worlds, [World(20000)], leaf, 42, 2, 4, True, tmp_path, 2)
    assert np.isfinite(scheduler.weights).all()
    assert metrics["episodes"] == 8
    assert np.linalg.norm(np.load(tmp_path / "last.npz")["weights"]) > 0
    policy, stats = compile_policy(World(40000), leaf, 8, "learned", scheduler, 4)
    assert policy.shape == (6, 12)
    assert stats["transition_calls_mean"] == 8


def test_crossed_bootstrap_preserves_pairing():
    assert bootstrap(np.zeros((3, 4)), draws=50) == [0., 0.]
    assert bootstrap(np.ones((3, 4)), draws=50) == [1., 1.]


@pytest.mark.parametrize("budget,t", [(0, 0), (-1, 0), (8, -1), (8, 4)])
def test_invalid_budget_or_time(budget, t):
    with pytest.raises(ValueError):
        search(CountingWorld(), ConstantLeaf(), 0, t, budget, np.random.default_rng(0))
