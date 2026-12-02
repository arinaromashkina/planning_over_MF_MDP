"""MF H9: learned heads, valid posterior transitions, and matched search controls.

MF states are beliefs, not true preferences. Only imagined skip transitions vary;
the actual-history observer is shared and records every exposure, with positive
fold-in only for engagement. All evaluation returns come from the true simulator.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
import time

import numpy as np

from mf_mdp.envs.continuous_env import EnvC, EnvCConfig
from mf_mdp.mdp import MFState, fold_in_general
from mf_mdp.mf import IALSConfig, train_ials, user_state
from mf_mdp.models.features import FeatureEncoder, features_for
from mf_mdp.models.response import (LogisticResponseModel, brier_score,
                                    expected_calibration_error, log_loss, roc_auc)


ARMS = ("S0_repaired_negative", "S1_identity", "S2_skip_decay", "positive_on_skip_control")
REGIMES = ("legacy_negative", "skip_identity", "skip_drift")


class MFTruth(EnvC):
    """Existing Env-C with explicit controlled skip semantics and paired noise."""

    def __init__(self, seed: int, regime: str, offset: float = 0.0):
        if regime not in REGIMES:
            raise ValueError(regime)
        super().__init__(EnvCConfig(seed=seed))
        self.regime, self.offset = regime, offset
        if regime != "legacy_negative":
            self.cfg = replace(self.cfg, alpha_neg=0., lam=0. if regime == "skip_identity" else .1)
        if regime == "skip_drift":
            anchor = np.random.default_rng(seed + 81000).normal(size=self.cfg.d)
            self.theta0 = anchor / np.linalg.norm(anchor)
        nodes, weights = np.polynomial.hermite.hermgauss(16)
        self.noise_nodes = np.sqrt(2.) * self.cfg.sigma_obs * nodes
        self.noise_weights = weights / np.sqrt(np.pi)

    def engagement_prob(self, theta: np.ndarray, i: int, eps: float = 0.) -> float:
        return super().engagement_prob(theta, i, eps + self.offset)

    def response_average(self, theta: np.ndarray, items: np.ndarray) -> np.ndarray:
        logits = self.cfg.a * (self.V[items] @ theta) + self.cfg.b * self.q[items] + self.offset
        return (1. / (1. + np.exp(-np.clip(logits[:, None] + self.noise_nodes, -30, 30)))) @ self.noise_weights

    def next_theta(self, theta: np.ndarray, item: int, engaged: bool) -> np.ndarray:
        if not isinstance(engaged, (bool, np.bool_)):
            raise ValueError("Censored or unknown response is not a negative label")
        if not engaged and self.regime == "skip_identity":
            return theta.copy()
        alpha = self.cfg.alpha_pos if engaged else self.cfg.alpha_neg
        nxt = (1 - self.cfg.lam) * theta + alpha * self.V[item] + self.cfg.lam * self.theta0
        norm = np.linalg.norm(nxt)
        return nxt / norm if norm else theta.copy()

    def paired_step(self, theta: np.ndarray, f: int, item: int, noise: float,
                    response_draw: float, term_draw: float) -> tuple:
        engaged = bool(response_draw < self.engagement_prob(theta, item, noise))
        reward = self.reward(theta, f, item, engaged)
        term = bool(term_draw < self.termination_prob(theta, item))
        nxt = self.next_theta(theta, item, engaged)
        return reward, term, nxt, min(2, f + 1) if engaged else f, engaged


def initial_thetas(n: int, dim: int, seed: int) -> np.ndarray:
    """Unit initial states so cosine has its stated meaning even on the first step."""
    theta = np.random.default_rng(seed).normal(size=(n, dim))
    return theta / np.linalg.norm(theta, axis=1, keepdims=True)


def logged_trajectories(env: MFTruth, n: int, seed: int) -> list[list[tuple]]:
    rng = np.random.default_rng(seed)
    logs = []
    for theta in initial_thetas(n, env.cfg.d, seed + 1):
        consumed, f, trajectory = set(), 0, []
        for _ in range(env.cfg.H):
            avail = np.array([a for a in range(env.n_items) if a not in consumed])
            item = int(rng.choice(avail)) if rng.random() < .3 else int(avail[np.argmax(env.q[avail] * (env.V[avail] @ theta))])
            reward, term, theta, f, engaged = env.paired_step(
                theta, f, item, rng.normal(0, env.cfg.sigma_obs), rng.random(), rng.random())
            trajectory.append((item, engaged, term, reward))
            consumed.add(item)
            if term:
                break
        logs.append(trajectory)
    return logs


def posterior_transition(state: MFState, V: np.ndarray, item: int, engaged: bool,
                         cfg: IALSConfig, arm: str = "S1_identity") -> MFState:
    if not isinstance(engaged, (bool, np.bool_)):
        raise ValueError("Censored or unknown response is not a negative label")
    if arm not in ARMS:
        raise ValueError(arm)
    if item in state.consumed:
        raise ValueError("Confirmed exposures cannot be repeated in this experiment")
    if engaged or arm == "positive_on_skip_control":
        P, u, _ = fold_in_general(state, V[item], cfg.alpha, 1 + cfg.alpha)
    elif arm == "S0_repaired_negative":
        # A new negative observation adds precision. Historical -0.5*alpha
        # removes precision and is often indefinite; it is audited, not reused.
        P, u, _ = fold_in_general(state, V[item], .5 * cfg.alpha, 0.)
    else:
        P, u = state.P.copy(), state.u.copy()
        if arm == "S2_skip_decay":
            u *= .9  # documented MF-space heuristic, not an oracle drift map
    return MFState(P, u, tuple(sorted((*state.consumed, item))))


def all_features(state: MFState, V: np.ndarray, log_pop: np.ndarray) -> np.ndarray:
    """Vectorized existing features_for; parity is tested item by item."""
    dot = V @ state.u
    vn = np.linalg.norm(V, axis=1)
    un = np.linalg.norm(state.u)
    leverage = np.einsum("ij,jk,ik->i", V, state.P, V)
    cosine = np.divide(dot, un * vn, out=np.zeros_like(dot), where=un * vn > 0)
    summary = np.array([len(state.consumed), np.trace(state.P), np.linalg.norm(state.P), un])
    return np.column_stack((np.broadcast_to(summary, (len(V), 4)), cosine, dot,
                            leverage, np.abs(leverage / (1 + leverage) * (1 - dot)), vn, log_pop))


@dataclass
class MFModel:
    V: np.ndarray
    cfg: IALSConfig
    log_pop: np.ndarray
    encoder: FeatureEncoder
    response: LogisticResponseModel
    hazard: LogisticResponseModel
    q_logged: np.ndarray
    kappa: float = .3
    gamma: float = .9

    def initial_state(self) -> MFState:
        return user_state(self.V, np.empty(0, dtype=np.int64), self.cfg)

    def heads(self, state: MFState, f: int, quality: np.ndarray) -> tuple:
        x = all_features(state, self.V, self.log_pop)
        z = self.encoder.transform(x)
        p = self.response.predict_proba(z)
        hazard = self.hazard.predict_proba(z)
        reward_if_positive = quality * np.maximum(x[:, 4], 0.) * (1 - self.kappa * f)
        available = np.array([i for i in range(len(self.V)) if i not in state.consumed], dtype=int)
        return available, p, hazard, reward_if_positive

    def successor(self, state: MFState, item: int, engaged: bool, arm: str) -> MFState:
        return posterior_transition(state, self.V, item, engaged, self.cfg, arm)


def trajectory_features(model: MFModel, trajectories: list[list[tuple]]) -> tuple:
    features, labels, terms = [], [], []
    invalid, total, minimum = 0, 0, np.inf
    for trajectory in trajectories:
        state = model.initial_state()
        for item, engaged, terminated, _ in trajectory:
            x = all_features(state, model.V, model.log_pop)
            features.append(x[item])
            labels.append(engaged)
            terms.append(terminated)
            available = [a for a in range(len(model.V)) if a not in state.consumed]
            den = 1 - .5 * model.cfg.alpha * x[available, 6]
            invalid += int((den <= 0).sum())
            total += len(den)
            minimum = min(minimum, float(den.min()))
            state = model.successor(state, item, engaged, "S1_identity")
    return np.asarray(features), np.asarray(labels), np.asarray(terms), {
        "historical_negative_precision_denominator_min": minimum,
        "historical_invalid_proposals": invalid, "historical_proposals": total,
        "historical_invalid_fraction": invalid / total,
        "raw_historical_baseline_in_primary_comparison": False}


def train_model(trajectories: list[list[tuple]], seed: int) -> tuple[MFModel, dict]:
    cfg = IALSConfig(dim=16, alpha=10., lam=.1, n_iter=15)
    positives = np.array([(user, item) for user, tr in enumerate(trajectories)
                          for item, engaged, _, _ in tr if engaged], dtype=np.int64).reshape(-1, 2)
    if not len(positives):
        raise ValueError("No positive training interactions")
    _, V = train_ials(positives, len(trajectories), 30, cfg, seed)
    exposures = np.bincount([e[0] for tr in trajectories for e in tr], minlength=30)
    engagements = np.bincount(positives[:, 1], minlength=30)
    rate = engagements.sum() / exposures.sum()
    q_logged = (engagements + 5. * rate) / (exposures + 5.)
    model = MFModel(V, cfg, np.log1p(engagements), FeatureEncoder(),
                    LogisticResponseModel(n_steps=800), LogisticResponseModel(n_steps=800), q_logged)
    X, y, term, audit = trajectory_features(model, trajectories)
    z = model.encoder.fit_transform(X)
    model.response.fit(z, y)
    model.hazard.fit(z, term)
    audit.update({"training_positive_pairs": len(positives), "training_exposures": len(y),
                  "training_users": len(trajectories), "mf_uses_engaged_items_only": True})
    return model, audit


def predictive_metrics(model: MFModel, trajectories: list[list[tuple]]) -> dict:
    X, y, term, audit = trajectory_features(model, trajectories)
    z = model.encoder.transform(X)
    result = {"n": len(y), "positive_rate": float(y.mean()), "transition_audit": audit}
    for name, labels, prediction in (("response", y, model.response.predict_proba(z)),
                                      ("hazard", term, model.hazard.predict_proba(z))):
        auc = roc_auc(labels, prediction)
        result[name] = {"log_loss": log_loss(labels, prediction), "brier": brier_score(labels, prediction),
                         "ece": expected_calibration_error(labels, prediction),
                         "auc": auc if np.isfinite(auc) else None}
    return result


class MFPlanner:
    """Same Bellman model for exhaustive depth-2 and chance-node UCT + exact leaf.

    Every unexposed catalog item is eligible. All arms use the same learned heads,
    utility, horizon, observer and readout. Only imagined skip successors differ.
    """

    def __init__(self, model: MFModel, arm: str, quality: np.ndarray,
                 method: str = "exact2", sims: int = 200):
        if method not in ("exact2", "mcts2", "greedy"):
            raise ValueError(method)
        self.model, self.arm, self.quality, self.method, self.sims = model, arm, quality, method, sims

    def branch_leaf(self, state: MFState, f: int, item: int, engaged: bool) -> float:
        nxt = self.model.successor(state, item, engaged, self.arm)
        avail, p, _, reward = self.model.heads(nxt, min(2, f + 1) if engaged else f, self.quality)
        return float(np.max((p * reward)[avail])) if len(avail) else 0.

    def exact_values(self, state: MFState, f: int, remaining: int) -> tuple:
        avail, p, hazard, reward = self.model.heads(state, f, self.quality)
        q = p * reward
        if remaining > 1:
            for item in avail:
                continuation = p[item] * self.branch_leaf(state, f, int(item), True)
                continuation += (1 - p[item]) * self.branch_leaf(state, f, int(item), False)
                q[item] += self.model.gamma * (1 - hazard[item]) * continuation
        return avail, q

    def action(self, state: MFState, f: int, remaining: int, rng: np.random.Generator) -> tuple[int, dict]:
        if remaining < 1:
            raise ValueError("No horizon remains")
        if self.method == "exact2":
            avail, q = self.exact_values(state, f, remaining)
            return int(avail[np.argmax(q[avail])]), {"simulations": 0, "leaf_nodes": 2 * len(avail) if remaining > 1 else 0}
        avail, p, hazard, reward = self.model.heads(state, f, self.quality)
        if not len(avail):
            raise ValueError("No unexposed action remains")
        if remaining == 1 or self.method == "greedy":
            return int(avail[np.argmax((p * reward)[avail])]), {"simulations": 0, "leaf_nodes": 0}
        visits = np.zeros(len(avail), dtype=int)
        q = np.zeros(len(avail))
        leaves = {}
        # A fresh finite tree per real decision. Each (action,outcome) identifies
        # a next-depth leaf, even when P,u remain identical to their root values.
        for sim in range(self.sims):
            unseen = np.flatnonzero(visits == 0)
            j = int(unseen[0]) if len(unseen) else int(np.argmax(q + 1.4 * np.sqrt(np.log(sim + 1) / visits)))
            item = int(avail[j])
            engaged = bool(rng.random() < p[item])
            terminated = bool(rng.random() < hazard[item])
            value = float(reward[item]) if engaged else 0.
            if not terminated:
                key = (item, engaged)
                if key not in leaves:
                    leaves[key] = self.branch_leaf(state, f, item, engaged)
                value += self.model.gamma * leaves[key]
            visits[j] += 1
            q[j] += (value - q[j]) / visits[j]
        return int(avail[np.argmax(q)]), {"simulations": self.sims, "leaf_nodes": len(leaves)}


def privileged_action(env: MFTruth, theta: np.ndarray, f: int,
                      consumed: tuple[int, ...], remaining: int) -> int:
    """True-model depth-2 reference, not a full-horizon optimum or regret bound."""
    avail = np.array([i for i in range(env.n_items) if i not in consumed])
    p = env.response_average(theta, avail)
    reward = env.q[avail] * (env.V[avail] @ theta) * (1 - env.cfg.kappa_sat * f)
    q = p * reward
    if remaining > 1:
        for j, item in enumerate(avail):
            next_avail = avail[avail != item]
            leaf = 0.
            for engaged, probability in ((True, p[j]), (False, 1 - p[j])):
                nxt = env.next_theta(theta, int(item), engaged)
                nf = min(2, f + 1) if engaged else f
                r = env.q[next_avail] * (env.V[next_avail] @ nxt) * (1 - env.cfg.kappa_sat * nf)
                leaf += probability * float(np.max(env.response_average(nxt, next_avail) * r))
            q[j] += env.cfg.gamma * (1 - env.termination_prob(theta, int(item))) * leaf
    return int(avail[np.argmax(q)])


def evaluate_mf(env: MFTruth, model: MFModel, planner: MFPlanner | None,
                users: int, seed: int) -> tuple[np.ndarray, dict]:
    thetas = initial_thetas(users, env.cfg.d, seed + 50000)
    rng = np.random.default_rng(seed + 60000)
    noise = rng.normal(0., env.cfg.sigma_obs, (users, env.cfg.H))
    uniforms = rng.random((users, env.cfg.H, 2))
    returns = np.zeros(users)
    count = positive = terminated = nodes = simulations = 0
    latency, calibration_p, calibration_y = [], [], []
    for user, theta in enumerate(thetas):
        state, f = model.initial_state(), 0
        for t in range(env.cfg.H):
            start = time.perf_counter()
            if planner is None:
                item = privileged_action(env, theta, f, state.consumed, env.cfg.H - t)
                stats = {"leaf_nodes": 0, "simulations": 0}
            else:
                plan_rng = np.random.default_rng(np.random.SeedSequence([seed, user, t, 70000]))
                item, stats = planner.action(state, f, env.cfg.H - t, plan_rng)
            latency.append(time.perf_counter() - start)
            nodes += stats["leaf_nodes"]
            simulations += stats["simulations"]
            assert item not in state.consumed
            _, p, _, _ = model.heads(state, f, model.q_logged)
            reward, term, theta, f, engaged = env.paired_step(theta, f, item, noise[user, t], *uniforms[user, t])
            calibration_p.append(p[item])
            calibration_y.append(engaged)
            returns[user] += env.cfg.gamma ** t * reward
            positive += engaged
            count += 1
            # Identical actual-history observer across every model arm/search.
            state = model.successor(state, item, engaged, "S1_identity")
            if term:
                terminated += 1
                break
    y, p = np.asarray(calibration_y), np.asarray(calibration_p)
    return returns, {"J_mean": float(returns.mean()), "J_std": float(returns.std()),
                     "exposures": count, "response_fraction": positive / count,
                     "no_response_fraction": 1 - positive / count,
                     "unique_items_mean": count / users, "repeated_exposure_rate": 0.,
                     "termination_rate": terminated / users,
                     "latency_mean_s": float(np.mean(latency)), "latency_p95_s": float(np.quantile(latency, .95)),
                     "leaf_nodes_mean": nodes / count, "simulations": simulations,
                     "on_policy_response_ece": expected_calibration_error(y, p),
                     "on_policy_response_brier": brier_score(y, p)}
