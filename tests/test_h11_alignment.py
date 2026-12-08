"""H11 invariants: alignment metrics, masked MCTS readout, aligned ranker.

Covers (design doc docs/H11_VALUE_ALIGNMENT_DESIGN.md sec. 7):
- midranks/spearman/auc on known distributions (monotone, reversed, ties, constant);
- internal_features == direct paper quantities (cos, leverage tau, Delta_s, eq. (8));
- masked MCTS: respects the allowed mask, deterministic, empty-mask sentinel, and
  coincides with planners.planK_topk's first action when the mask is all-allowed;
- AlignedRanker: recovers a separable signal, feature subsets work, no-fit error,
  constant-column safety;
- no-leakage: ranker fitted on one distribution does not see eval rows (train stats
  frozen at fit).
"""

import sys
from pathlib import Path

import numpy as np
import pytest

from mf_mdp.alignment import (FEATURE_NAMES, AlignedRanker, MaskedMCTSConfig,
                              internal_features, masked_mcts_best_action, midranks,
                              spearman, auc)
from mf_mdp.alignment.ranker import COS_IDX, POP_IDX
from mf_mdp.mdp import MFState, fold_in, reward, similarity
from mf_mdp.planning.planners import PlannerConfig, planK_topk

D = 8
N_ITEMS = 60


def make_state(seed=0, n=N_ITEMS, d=D):
    rng = np.random.default_rng(seed)
    V = rng.normal(0, 1, (n, d))
    V /= np.linalg.norm(V, axis=1, keepdims=True)
    A = 0.1 * np.eye(d) + V.T @ V
    P = np.linalg.inv(A)
    u = rng.normal(0, 1, d)
    return V, P, u


class StandInState:
    """Duck-typed U0 ArmState: fixed (A, b, P) with .u()/.matrices()."""

    def __init__(self, A, b):
        self.A, self.b = A, b

    def matrices(self):
        return self.A, self.b, np.linalg.inv(self.A)

    def u(self):
        return np.linalg.solve(self.A, self.b)


# --------------------------------------------------------------------------- metrics
def test_midranks_ties():
    r = midranks(np.array([10.0, 20.0, 20.0, 30.0]))
    assert np.allclose(r, [1.0, 2.5, 2.5, 4.0])


def test_spearman_extremes():
    x = np.arange(50, dtype=float)
    assert spearman(x, x) == pytest.approx(1.0)
    assert spearman(x, -x) == pytest.approx(-1.0)
    assert np.isnan(spearman(x, np.ones(50)))
    rng = np.random.default_rng(0)
    y = x + rng.normal(0, 0.01, 50)
    assert spearman(x, y) > 0.99


def test_auc_separation():
    y = np.array([0, 0, 0, 1, 1, 1])
    assert auc(y, np.array([0.1, 0.2, 0.3, 0.7, 0.8, 0.9])) == pytest.approx(1.0)
    assert auc(y, np.array([0.9, 0.8, 0.7, 0.3, 0.2, 0.1])) == pytest.approx(0.0)
    assert np.isnan(auc(np.ones(5), np.arange(5.0)))


# --------------------------------------------------------------------------- features
def test_internal_features_match_paper_quantities():
    V, P, u = make_state()
    A = np.linalg.inv(P)
    st = StandInState(A, A @ u)  # solve(A, b) == u
    vnorm = np.linalg.norm(V, axis=1)
    log_pop = np.log1p(np.arange(len(V), dtype=float))
    cand = np.arange(0, len(V), 3)
    F = internal_features(st, V, vnorm, log_pop, cand, eta=1.0)
    assert F.shape == (len(cand), len(FEATURE_NAMES))
    for row, a in enumerate(cand):
        v = V[a]
        _, _, ds = fold_in(MFState(P=P, u=u, consumed=()), v)
        tau = float(v @ P @ v)
        assert F[row, 0] == pytest.approx(similarity(u, v, "cos"), abs=1e-12)
        assert F[row, 1] == pytest.approx(tau, abs=1e-10)
        assert F[row, 2] == pytest.approx(ds, abs=1e-12)
        assert F[row, 3] == pytest.approx(1.0 / (1.0 + abs(ds)), abs=1e-12)
        assert F[row, 4] == pytest.approx(log_pop[a], abs=1e-12)
        # the full eq. (8) value is recoverable: cos + eta * eta_term == reward
        assert F[row, 0] + F[row, 3] == pytest.approx(
            reward(u, v, ds, 1.0, "cos"), abs=1e-12)


# --------------------------------------------------------------------------- MCTS
def test_masked_mcts_respects_mask_and_determinism():
    V, P, u = make_state()
    state = MFState(P=P, u=u, consumed=())
    allowed = np.zeros(len(V), dtype=bool)
    allowed[[3, 7, 11, 42]] = True
    cfg = MaskedMCTSConfig(n_simulations=40, horizon=4, expansion_width=5)
    a1 = masked_mcts_best_action(V, state, allowed, cfg)
    a2 = masked_mcts_best_action(V, state, allowed, cfg)
    assert a1 in (3, 7, 11, 42)
    assert a1 == a2


def test_masked_mcts_empty_mask():
    V, P, u = make_state()
    state = MFState(P=P, u=u, consumed=())
    allowed = np.zeros(len(V), dtype=bool)
    assert masked_mcts_best_action(V, state, allowed, MaskedMCTSConfig()) == -1


def test_masked_mcts_matches_unmasked_plank():
    V, P, u = make_state()
    state = MFState(P=P, u=u, consumed=(5, 9))
    allowed = np.ones(len(V), dtype=bool)
    cfg = MaskedMCTSConfig(n_simulations=60, horizon=5, expansion_width=10)
    a_masked = masked_mcts_best_action(V, state, allowed, cfg)
    pcfg = PlannerConfig(method="plank", eta=cfg.eta, gamma=cfg.gamma, c_uct=cfg.c_uct,
                         expansion_width=cfg.expansion_width,
                         n_simulations=cfg.n_simulations, horizon=cfg.horizon)
    recs = planK_topk(V, state, 1, pcfg, np.random.default_rng(0))
    assert a_masked == recs[0]


# --------------------------------------------------------------------------- ranker
def test_aligned_ranker_recovers_signal():
    rng = np.random.default_rng(0)
    n = 4000
    X = rng.normal(0, 1, (n, 5))
    logit = 3.0 * X[:, COS_IDX] - 1.0 * X[:, POP_IDX]
    y = (rng.random(n) < 1.0 / (1.0 + np.exp(-logit))).astype(float)
    r = AlignedRanker().fit(X[:3000], y[:3000])
    p = r.predict_proba(X[3000:])
    assert auc(y[3000:], p) > 0.8
    r_cos = AlignedRanker(feature_idx=(COS_IDX,)).fit(X[:3000], y[:3000])
    p_cos = r_cos.predict_proba(X[3000:])
    assert auc(y[3000:], p_cos) > 0.7
    assert r_cos.model.weights.shape == (1,)


def test_aligned_ranker_guards():
    r = AlignedRanker()
    with pytest.raises(RuntimeError):
        r.predict_proba(np.zeros((2, 5)))
    X = np.zeros((100, 5))
    X[:, 0] = np.linspace(-1, 1, 100)
    y = (X[:, 0] > 0).astype(float)
    r = AlignedRanker().fit(X, y)  # constant columns must not break standardization
    p = r.predict_proba(X)
    assert auc(y, p) > 0.9


def test_aligned_ranker_train_stats_frozen():
    rng = np.random.default_rng(1)
    X_tr = rng.normal(0, 1, (500, 5))
    y_tr = (X_tr[:, 0] > 0).astype(float)
    r = AlignedRanker().fit(X_tr, y_tr)
    mean_before = r.mean_.copy()
    X_te = rng.normal(100, 5, (50, 5))  # wildly shifted eval rows
    r.predict_proba(X_te)
    assert np.allclose(r.mean_, mean_before)  # eval rows never refit the scaler


# --------------------------------------------------------------------------- Env-C GH
def test_envc_gauss_hermite_matches_monte_carlo():
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "experiments" / "h11"))
    import run_envc_alignment as e11c
    from mf_mdp.envs.continuous_env import EnvC, EnvCConfig

    env = EnvC(EnvCConfig(seed=0, sigma_obs=0.8))
    rng = np.random.default_rng(0)
    theta = rng.normal(0, 1, env.cfg.d)
    theta /= np.linalg.norm(theta)
    er_gh = e11c.true_expected_reward(env, theta, f=1)
    # Monte Carlo reference for the eps-expectation
    eps = rng.normal(0, env.cfg.sigma_obs, 200_000)
    cos = env.V @ theta
    p_mc = 1.0 / (1.0 + np.exp(-(env.cfg.a * cos[None, :] + env.cfg.b * env.q[None, :]
                                 + eps[:, None])))
    er_mc = env.q * cos * (1.0 - env.cfg.kappa_sat * 1) * p_mc.mean(axis=0)
    assert np.allclose(er_gh, er_mc, atol=2e-3)
