"""H9 transition semantics and independent exact/sampled cross-checks."""

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments/h9"))
from common import TransitionControl, action_value, evaluate, exact_evaluate, exact_policy, mcts_policy, tree_stats
from mf_mdp.envs.discrete_env import DPPolicy, EnvS, MCTSPolicy
from mf_mdp.envs.learned import ModelDP


def test_existing_identity_and_positive_assimilation():
    env = TransitionControl()
    rng = np.random.default_rng(9)
    assert all(env.next_mode(s, i, False, rng) == s for s in range(4) for i in range(10))
    frequency = np.mean([env.next_mode(0, 6, True, rng) == 2 for _ in range(4000)])
    assert frequency == pytest.approx(.6, abs=.03)


def test_drift_is_time_only_and_censored_is_not_negative():
    env = TransitionControl(drift=1.)
    for i in range(10):
        assert env.next_mode(0, i, False, np.random.default_rng(0)) == 1
    with pytest.raises(ValueError, match="censored"):
        env.next_mode(0, 0, None, np.random.default_rng(0))


def test_skip_exposures_consume_horizon_and_count_repeats():
    env = TransitionControl()
    env.engagement_prob = lambda *args: 0.
    env.termination_prob = lambda r: 0.
    policy = np.zeros((env.cfg.H, env.K, 3), dtype=int)
    returns, metrics = evaluate(env, policy, 3, 0)
    assert not returns.any()
    assert metrics["exposures"] == 3 * env.cfg.H
    assert metrics["unique_items_mean"] == 1
    assert metrics["repeated_exposure_rate"] == pytest.approx(5 / 6)
    assert metrics["no_positive_user_fraction"] == 1
    env.termination_prob = lambda r: 1.
    assert evaluate(env, policy, 3, 0)[1]["exposures"] == 3


def test_exact_oracle_matches_existing_dp_and_modeldp():
    env = TransitionControl()
    pi, values = exact_policy(env)
    legacy = DPPolicy(EnvS())
    np.testing.assert_allclose(values, legacy.V, atol=1e-12)
    np.testing.assert_array_equal(pi, legacy.pi)

    class TrueResponse:
        def predict(self, env, s, f, i):
            return env.engagement_prob(s, i)

    model = ModelDP(env, TrueResponse(), env.cfg.rho)
    np.testing.assert_allclose(model.V, values, atol=1e-12)


@pytest.mark.parametrize("drift,forced", [(0., False), (.15, False), (.15, True)])
def test_sampled_transitions_and_returns_match_exact_law(drift, forced):
    env = TransitionControl(drift=drift, force_positive=forced, horizon=3)
    future = np.arange(12, dtype=float).reshape(4, 3) / 10
    exact = action_value(env, future, 0, 1, 6)
    rng = np.random.default_rng(7)
    samples, paired = [], []
    for _ in range(20000):
        r, term, ns, nf = env.step(0, 1, 6, rng)
        samples.append(r + env.cfg.gamma * (1 - term) * future[ns, nf])
        r, term, ns, nf, _ = env.paired_step(0, 1, 6, rng.random(4))
        paired.append(r + env.cfg.gamma * (1 - term) * future[ns, nf])
    assert np.mean(samples) == pytest.approx(exact, abs=.015)
    assert np.mean(paired) == pytest.approx(exact, abs=.015)
    policy, values = exact_policy(env)
    np.testing.assert_allclose(exact_evaluate(env, policy), values)
    rets, _ = evaluate(env, policy, 20000, 13)
    assert rets.mean() == pytest.approx(values[0, 0, 0], abs=.01)


def test_identity_outcomes_form_finite_tree_and_remaining_horizon():
    env = TransitionControl(horizon=3)
    env.engagement_prob = lambda *args: 0.
    env.termination_prob = lambda r: 0.
    planner = MCTSPolicy(env)
    root = {"N": 0, "children": {}}
    rng = np.random.default_rng(9)
    for _ in range(100):
        planner._sim(root, 0, 0, 0, rng)
    size, depth = tree_stats(root)
    assert size > 1 and depth <= 2
    last = {"N": 0, "children": {}}
    for _ in range(30):
        planner._sim(last, 0, 0, 2, rng)
    assert tree_stats(last) == (1, 0)


def test_planning_and_evaluation_seed_reproducibility():
    env = TransitionControl(horizon=2)
    p1, _ = mcts_policy(env, 30, 2)
    p2, _ = mcts_policy(env, 30, 2)
    np.testing.assert_array_equal(p1, p2)
    np.testing.assert_array_equal(evaluate(env, p1, 50, 20)[0], evaluate(env, p2, 50, 20)[0])
