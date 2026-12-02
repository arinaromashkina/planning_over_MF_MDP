"""MF H9: matrix validity, observed-vs-imagined state, and independent backups."""

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments/h9"))
from mf_common import (ARMS, MFModel, MFPlanner, MFTruth, all_features, evaluate_mf,
                        posterior_transition, privileged_action)
from mf_mdp.envs.continuous_env import EnvC, EnvCConfig
from mf_mdp.mdp import MFState
from mf_mdp.mf import IALSConfig, user_state
from mf_mdp.models.features import FeatureEncoder, features_for


@pytest.fixture
def setup():
    V = np.random.default_rng(42).normal(size=(30, 4))
    cfg = IALSConfig(dim=4, alpha=10, lam=.1)
    return V, cfg, user_state(V, np.array([0, 1]), cfg)


@pytest.mark.parametrize("arm", ARMS)
def test_positive_update_direct_recomputation(setup, arm):
    V, cfg, state = setup
    nxt = posterior_transition(state, V, 2, True, cfg, arm)
    direct = user_state(V, np.array([0, 1, 2]), cfg)
    np.testing.assert_allclose(nxt.P, direct.P, atol=1e-12)
    np.testing.assert_allclose(nxt.u, direct.u, atol=1e-12)


def test_negative_adds_valid_precision_and_identity_only_changes_exposure(setup):
    V, cfg, state = setup
    nxt = posterior_transition(state, V, 2, False, cfg, "S0_repaired_negative")
    A = np.linalg.inv(state.P)
    expected_A = A + .5 * cfg.alpha * np.outer(V[2], V[2])
    np.testing.assert_allclose(nxt.P, np.linalg.inv(expected_A), atol=1e-12)
    np.testing.assert_allclose(nxt.u, np.linalg.solve(expected_A, A @ state.u), atol=1e-12)
    assert np.linalg.eigvalsh(nxt.P).min() > 0
    identity = posterior_transition(state, V, 2, False, cfg, "S1_identity")
    np.testing.assert_array_equal(identity.P, state.P)
    np.testing.assert_array_equal(identity.u, state.u)
    assert identity.consumed == (0, 1, 2) and state.consumed == (0, 1)
    decay = posterior_transition(state, V, 2, False, cfg, "S2_skip_decay")
    np.testing.assert_allclose(decay.u, .9 * state.u)
    np.testing.assert_array_equal(decay.P, state.P)
    with pytest.raises(ValueError, match="Censored"):
        posterior_transition(state, V, 2, None, cfg)
    with pytest.raises(ValueError, match="repeated"):
        posterior_transition(state, V, 0, True, cfg)


def test_vector_features_match_existing_encoder(setup):
    V, _, state = setup
    pop = np.arange(30, dtype=float)
    vectorized = all_features(state, V, pop)
    reference = np.stack([features_for(state, V, i, pop) for i in range(30)])
    np.testing.assert_allclose(vectorized, reference, rtol=1e-12, atol=1e-12)


def test_true_identity_and_drift_separate_action_from_time():
    theta = np.ones(16) / 4
    identity = MFTruth(0, "skip_identity")
    for item in (0, 1):
        np.testing.assert_array_equal(identity.next_theta(theta, item, False), theta)
        assert not np.allclose(identity.next_theta(theta, item, True), theta)
    drift = MFTruth(0, "skip_drift")
    np.testing.assert_array_equal(drift.next_theta(theta, 0, False), drift.next_theta(theta, 1, False))
    assert not np.allclose(drift.next_theta(theta, 0, False), theta)


def test_legacy_true_environment_parity_with_fixed_draws():
    legacy = EnvC(EnvCConfig(seed=5))
    tested = MFTruth(5, "legacy_negative")
    theta = np.ones(16) / 4
    for seed in range(30):
        rng = np.random.default_rng(seed)
        noise, y, term = rng.normal(0, .5), rng.random(), rng.random()
        left = legacy.step(theta, 1, 2, np.random.default_rng(seed))
        right = tested.paired_step(theta, 1, 2, noise, y, term)
        assert left[:2] == right[:2] and left[3:] == right[3:]
        np.testing.assert_allclose(left[2], right[2])


class ConstantHead:
    def __init__(self, value):
        self.value = value

    def predict_proba(self, X):
        return np.full(len(X), self.value)


def simple_model(setup):
    V, cfg, _ = setup
    enc = FeatureEncoder(np.zeros(10), np.ones(10))
    return MFModel(V, cfg, np.zeros(30), enc, ConstantHead(.6), ConstantHead(.2), np.linspace(.2, 1., 30))


def test_depth2_backup_independent_enumeration(setup):
    model = simple_model(setup)
    state = setup[2]
    for arm in ARMS:
        planner = MFPlanner(model, arm, model.q_logged)
        avail, actual = planner.exact_values(state, 1, 2)
        for item in avail:
            v = model.V[item]
            cosine = state.u @ v / (np.linalg.norm(state.u) * np.linalg.norm(v))
            expected = .6 * model.q_logged[item] * max(cosine, 0) * .7
            for engaged, probability in ((True, .6), (False, .4)):
                successor = model.successor(state, int(item), engaged, arm)
                leaf = []
                for b in range(30):
                    if b in successor.consumed:
                        continue
                    v = model.V[b]
                    cos = successor.u @ v / (np.linalg.norm(successor.u) * np.linalg.norm(v))
                    leaf.append(.6 * model.q_logged[b] * max(cos, 0) * (1 - .3 * (2 if engaged else 1)))
                expected += probability * .9 * .8 * max(leaf)
            assert actual[item] == pytest.approx(expected, abs=1e-12)


def test_no_free_horizon_and_seeded_mcts(setup):
    model = simple_model(setup)
    state = setup[2]
    choices = []
    for arm in ARMS:
        planner = MFPlanner(model, arm, model.q_logged, "mcts2", 100)
        a, stats = planner.action(state, 0, 1, np.random.default_rng(1))
        assert stats == {"simulations": 0, "leaf_nodes": 0}
        choices.append(a)
        left = planner.action(state, 0, 2, np.random.default_rng(2))
        right = planner.action(state, 0, 2, np.random.default_rng(2))
        assert left == right
        assert left[1]["leaf_nodes"] <= 2 * (30 - len(state.consumed))
    assert len(set(choices)) == 1


def test_mcts_approaches_exact_action_value(setup):
    model = simple_model(setup)
    state = setup[2]
    planner = MFPlanner(model, "S1_identity", model.q_logged, "mcts2", 30000)
    avail, q = planner.exact_values(state, 0, 2)
    action, _ = planner.action(state, 0, 2, np.random.default_rng(9))
    assert q[avail].max() - q[action] < .02


def test_paired_evaluation_and_zero_repeats(setup):
    model = simple_model(setup)
    env = MFTruth(0, "skip_identity")
    # A model's latent dimension need not equal true theta's dimension.
    planner = MFPlanner(model, "S1_identity", model.q_logged, "greedy")
    a, metrics_a = evaluate_mf(env, model, planner, 12, 0)
    b, metrics_b = evaluate_mf(env, model, planner, 12, 0)
    np.testing.assert_array_equal(a, b)
    assert metrics_a["exposures"] == metrics_b["exposures"] <= 12 * env.cfg.H
    assert metrics_a["repeated_exposure_rate"] == 0


def test_privileged_last_step_maximizes_true_expected_reward():
    env = MFTruth(2, "skip_drift")
    theta = np.ones(16) / 4
    items = np.arange(1, 30)
    expected = env.response_average(theta, items) * env.q[items] * (env.V[items] @ theta)
    assert privileged_action(env, theta, 0, (0,), 1) == int(items[np.argmax(expected)])
