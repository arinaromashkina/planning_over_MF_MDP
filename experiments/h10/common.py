"""Controlled H10 worlds, independent DP evaluator and logged-value regression."""

from __future__ import annotations

from dataclasses import dataclass, replace
import numpy as np

from mf_mdp.envs.discrete_env import EnvS, EnvSConfig


class World:
    """Perturbed Env-S catalogs; known stochastic model for the mechanism test.

    Catalog identities never enter scheduler/value features. Sampling and exact
    transition integration are independent implementations, tested against each other.
    """

    n_actions = 10
    n_states = 12

    def __init__(self, seed: int, horizon: int = 6):
        rng = np.random.default_rng(seed)
        offset = float(rng.choice([-1.5, 0., 1.5]))
        self.env = EnvS(replace(EnvSConfig(), H=horizon, theta0=.5 - offset / 4))
        self.env.M = np.array([rng.dirichlet(row * 60) for row in self.env.M])
        self.env.q = np.clip(self.env.q + rng.normal(0, .08, 10), .05, .99)
        order = rng.permutation(10)
        self.env.M, self.env.q = self.env.M[order], self.env.q[order]
        self.seed, self.offset = seed, offset
        self.horizon, self.gamma = horizon, self.env.cfg.gamma
        self.p = np.array([[self.env.engagement_prob(s // 3, a) for a in range(10)] for s in range(12)])
        self.r = np.array([[self.env.reward(s // 3, s % 3, a, True) for a in range(10)] for s in range(12)])
        self.expected = self.p * self.r
        self.survive = np.zeros((12, 10, 12))
        for state in range(12):
            s, f = divmod(state, 3)
            for a in range(10):
                p, r = self.p[state, a], self.r[state, a]
                dominant = int(self.env.M[a].argmax())
                nf = self.env.next_fatigue(s, f, a)
                for ns, prob in ((s, 1 - self.env.cfg.rho), (dominant, self.env.cfg.rho)):
                    self.survive[state, a, ns * 3 + nf] += p * (1 - self.env.termination_prob(r)) * prob
                self.survive[state, a, state] += (1 - p) * (1 - self.env.termination_prob(0.))
        self._features = np.stack([np.stack([self.features(s, t) for s in range(12)])
                                   for t in range(horizon)])

    def immediate(self, state: int) -> np.ndarray:
        return self.expected[state]

    def step(self, state: int, action: int, rng: np.random.Generator) -> tuple[float, bool, int]:
        return self.paired_step(state, action, rng.random(3))

    def paired_step(self, state: int, action: int, draws: np.ndarray) -> tuple[float, bool, int]:
        s, f = divmod(state, 3)
        engaged = draws[0] < self.p[state, action]
        reward = float(self.r[state, action]) if engaged else 0.
        terminal = bool(draws[1] < self.env.termination_prob(reward))
        ns = int(self.env.M[action].argmax()) if engaged and draws[2] < self.env.cfg.rho else s
        nf = self.env.next_fatigue(s, f, action) if engaged else f
        return reward, terminal, ns * 3 + nf

    def features(self, state: int, t: int) -> np.ndarray:
        rewards = np.sort(self.immediate(state))
        h = (self.horizon - t) / self.horizon
        f = state % 3 / 2
        x = np.array([1., rewards[-1], rewards[-2], rewards.mean(), rewards.std(),
                      self.p[state].mean(), f, f * f, self.env.q.max(), self.env.q.mean()])
        return np.concatenate([x, x * h, x * h * h])

    def exact(self, policy: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
        """Independent Bellman evaluation; never used as scheduler training labels."""
        values = np.zeros((self.horizon + 1, 12))
        actions = np.zeros((self.horizon, 12), dtype=int)
        for t in reversed(range(self.horizon)):
            qs = self.expected + self.gamma * np.einsum("san,n->sa", self.survive, values[t + 1])
            actions[t] = qs.argmax(axis=1) if policy is None else policy[t]
            values[t] = qs[np.arange(12), actions[t]]
        return actions, values


@dataclass
class LoggedValue:
    """Frozen ridge V_logging from epsilon-greedy Monte Carlo returns, not V*."""

    weights: np.ndarray

    def predict(self, model: World, state: int, t: int) -> float:
        if t >= model.horizon:
            return 0.
        bound = (1 - model.gamma ** (model.horizon - t)) / (1 - model.gamma)
        return float(np.clip(model._features[t, state] @ self.weights, 0, bound))

    def table(self, model: World) -> "CachedValue":
        return CachedValue(np.array([[self.predict(model, s, t) for s in range(12)]
                                     for t in range(model.horizon)]))


@dataclass
class CachedValue:
    values: np.ndarray

    def predict(self, model: World, state: int, t: int) -> float:
        return float(self.values[t, state]) if t < model.horizon else 0.


def fit_value(worlds: list[World], trajectories: int, seed: int) -> tuple[LoggedValue, dict]:
    rng = np.random.default_rng(seed)
    xs, ys = [], []
    for _ in range(trajectories):
        w = worlds[int(rng.integers(len(worlds)))]
        state = int(rng.integers(12))
        start = int(rng.integers(w.horizon))
        rows = []
        for t in range(start, w.horizon):
            a = int(rng.integers(10)) if rng.random() < .3 else int(w.immediate(state).argmax())
            reward, terminal, ns = w.step(state, a, rng)
            rows.append((w._features[t, state], reward))
            state = ns
            if terminal:
                break
        g = 0.
        for x, reward in reversed(rows):
            g = reward + w.gamma * g
            xs.append(x)
            ys.append(g)
    X, y = np.stack(xs), np.array(ys)
    weights = np.linalg.solve(X.T @ X + .1 * np.eye(X.shape[1]), X.T @ y)
    return LoggedValue(weights), {"samples": len(y), "train_rmse": float(np.sqrt(np.mean((X @ weights - y) ** 2))),
                                 "label": "MC return of 0.3-epsilon-greedy logging policy"}
