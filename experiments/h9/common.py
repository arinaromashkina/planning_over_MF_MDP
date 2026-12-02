"""H9 controls around the existing Env-S; no replacement for its skip self-loop."""

from __future__ import annotations

import time
from dataclasses import replace

import numpy as np

from mf_mdp.envs.discrete_env import EnvS, EnvSConfig, MCTSPolicy


class TransitionControl(EnvS):
    """Change only mode transitions; retain response, fatigue, reward and hazard.

    Forced-positive is an intentionally misspecified transition-only control, NOT
    the existing stochastic baseline. Drift is action-independent per-step rotation.
    Env-S permits repeated exposures in every arm. Censoring is not modeled.
    """

    def __init__(self, offset: float = 0.0, drift: float = 0.0,
                 force_positive: bool = False, horizon: int = 6):
        super().__init__(replace(EnvSConfig(), H=horizon, theta0=0.5 - offset / 4.0))
        if not 0 <= drift <= 1:
            raise ValueError("drift must be a probability")
        self.drift = drift
        self.force_positive = force_positive

    def next_mode(self, s: int, i: int, engaged: bool,
                  rng: np.random.Generator) -> int:
        if not isinstance(engaged, (bool, np.bool_)):
            raise ValueError("Only observed boolean responses are supported; no censored labels")
        ns = super().next_mode(s, i, engaged or self.force_positive, rng)
        if self.drift and rng.random() < self.drift:
            ns = (ns + 1) % self.K
        return ns

    def successors(self, s: int, f: int, i: int, engaged: bool) -> list[tuple[int, int, float]]:
        """Exact transition law, independently cross-checked against sampled step."""
        dominant = int(np.argmax(self.M[i]))
        moves = engaged or self.force_positive
        modes = [(dominant, self.cfg.rho), (s, 1 - self.cfg.rho)] if moves else [(s, 1.0)]
        nf = self.next_fatigue(s, f, i) if engaged else f
        result = []
        for ns, prob in modes:
            if self.drift < 1:
                result.append((ns, nf, prob * (1 - self.drift)))
            if self.drift > 0:
                result.append(((ns + 1) % self.K, nf, prob * self.drift))
        return result

    def paired_step(self, s: int, f: int, i: int, draws: np.ndarray) -> tuple:
        """Four fixed exogenous slots: response, termination, assimilation, drift."""
        engaged = bool(draws[0] < self.engagement_prob(s, i))
        reward = self.reward(s, f, i, engaged)
        term = bool(draws[1] < self.termination_prob(reward))
        ns = s
        if (engaged or self.force_positive) and draws[2] < self.cfg.rho:
            ns = int(np.argmax(self.M[i]))
        if draws[3] < self.drift:
            ns = (ns + 1) % self.K
        nf = self.next_fatigue(s, f, i) if engaged else f
        return reward, term, ns, nf, engaged


def action_value(env: TransitionControl, future: np.ndarray, s: int, f: int, i: int) -> float:
    p = env.engagement_prob(s, i)
    q = 0.0
    for engaged, probability in ((True, p), (False, 1 - p)):
        reward = env.reward(s, f, i, engaged)
        continuation = sum(w * future[ns, nf] for ns, nf, w in env.successors(s, f, i, engaged))
        q += probability * (reward + env.cfg.gamma * (1 - env.termination_prob(reward)) * continuation)
    return float(q)


def exact_policy(env: TransitionControl) -> tuple[np.ndarray, np.ndarray]:
    values = np.zeros((env.cfg.H + 1, env.K, 3))
    policy = np.zeros((env.cfg.H, env.K, 3), dtype=int)
    for t in range(env.cfg.H - 1, -1, -1):
        for s in range(env.K):
            for f in range(3):
                qs = [action_value(env, values[t + 1], s, f, i) for i in range(env.n_items)]
                policy[t, s, f] = int(np.argmax(qs))
                values[t, s, f] = max(qs)
    return policy, values


def exact_evaluate(env: TransitionControl, policy: np.ndarray) -> np.ndarray:
    values = np.zeros((env.cfg.H + 1, env.K, 3))
    for t in range(env.cfg.H - 1, -1, -1):
        for s in range(env.K):
            for f in range(3):
                values[t, s, f] = action_value(env, values[t + 1], s, f, int(policy[t, s, f]))
    return values


def tree_stats(root: dict) -> tuple[int, int]:
    seen: set[int] = set()
    stack = [(root, 0)]
    max_depth = 0
    while stack:
        node, depth = stack.pop()
        if id(node) in seen:
            raise AssertionError("Cyclic or shared outcome node")
        seen.add(id(node))
        max_depth = max(max_depth, depth)
        for child in node["children"].values():
            stack.extend((nxt, depth + 1) for nxt in child["nodes"].values())
    return len(seen), max_depth


def mcts_policy(env: TransitionControl, sims: int, seed: int) -> tuple[np.ndarray, dict]:
    """Reuse existing chance-node UCT, starting at real t (remaining horizon).

    The historical MCTSPolicy.action always starts at zero; calling _sim with t
    avoids silently giving later decisions a fresh full horizon in this experiment.
    """
    planner = MCTSPolicy(env, n_sims=sims, rollout_greedy=True)
    policy = np.zeros((env.cfg.H, env.K, 3), dtype=int)
    latency, sizes, depths = [], [], []
    for t in range(env.cfg.H):
        for s in range(env.K):
            for f in range(3):
                rng = np.random.default_rng(np.random.SeedSequence([seed, t, s, f]))
                root = {"N": 0, "children": {}}
                start = time.perf_counter()
                for _ in range(sims):
                    planner._sim(root, s, f, t, rng)
                policy[t, s, f] = max(root["children"], key=lambda a: root["children"][a]["Q"])
                latency.append(time.perf_counter() - start)
                size, depth = tree_stats(root)
                assert depth < env.cfg.H - t
                sizes.append(size)
                depths.append(depth)
    return policy, {"latency_mean_s": float(np.mean(latency)),
                    "latency_p95_s": float(np.quantile(latency, .95)),
                    "tree_nodes_mean": float(np.mean(sizes)), "tree_depth_max": max(depths),
                    "decisions": len(latency), "simulations_per_decision": sims}


def evaluate(env: TransitionControl, policy: np.ndarray, users: int, seed: int) -> tuple[np.ndarray, dict]:
    """True-env paired rollouts; initial mode 0, fatigue 0 as in Phase 5."""
    rng = np.random.default_rng(seed)
    returns = np.zeros(users)
    exposures = responses = repeats = terminated = 0
    uniques, first_positive = [], []
    for user in range(users):
        draws = rng.random((env.cfg.H, 4))
        s, f, seen, first = 0, 0, set(), None
        for t in range(env.cfg.H):
            item = int(policy[t, s, f])
            repeats += item in seen
            seen.add(item)
            exposures += 1
            reward, term, s, f, engaged = env.paired_step(s, f, item, draws[t])
            responses += engaged
            if engaged and first is None:
                first = t + 1
            returns[user] += env.cfg.gamma ** t * reward
            if term:
                terminated += 1
                break
        uniques.append(len(seen))
        if first is not None:
            first_positive.append(first)
    return returns, {"J_mean": float(returns.mean()), "exposures": exposures,
                     "response_fraction": responses / exposures,
                     "no_response_fraction": 1 - responses / exposures,
                     "repeated_exposure_rate": repeats / exposures,
                     "unique_items_mean": float(np.mean(uniques)),
                     "termination_rate": terminated / users,
                     "no_positive_user_fraction": 1 - len(first_positive) / users,
                     "exposures_to_first_positive_conditional": float(np.mean(first_positive)) if first_positive else None}
