"""Chance-node MCTS with a hard simulator-call budget and learned allocation.

A budget unit is one sampled transition, including revisits. New tree nodes,
leaf predictions and scheduler calls are counted separately. No free rollouts.
The scheduler chooses an action or a leaf cutoff at visited non-root nodes;
this allocates both breadth and depth while retaining sampled-Q backpropagation.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Protocol
import time

import numpy as np


class SearchModel(Protocol):
    n_actions: int
    horizon: int
    gamma: float

    def immediate(self, state: int) -> np.ndarray: ...
    def step(self, state: int, action: int, rng: np.random.Generator) -> tuple[float, bool, int]: ...


class LeafModel(Protocol):
    def predict(self, model: SearchModel, state: int, t: int) -> float: ...


def softmax(logits: np.ndarray) -> np.ndarray:
    weights = np.exp(logits - np.max(logits))
    return weights / weights.sum()


@dataclass
class Scheduler:
    """Linear residual over UCT features; exact categorical score gradient.

    Sequential Gumbel-Top-1 handles a changing tree. This is not a one-shot
    top-k subset of a fixed frontier as in diffusion scheduling.
    """

    weights: np.ndarray = field(default_factory=lambda: np.zeros(36))
    budget_conditioned: bool = True

    def choose(self, features: np.ndarray, base: np.ndarray,
               rng: np.random.Generator, stochastic: bool = True) -> tuple[int, np.ndarray]:
        logits = base + features @ self.weights
        probs = softmax(logits)
        choice = int(np.argmax(logits + rng.gumbel(size=len(logits)))) if stochastic else int(np.argmax(logits))
        return choice, features[choice] - probs @ features


@dataclass
class Node:
    state: int
    t: int
    q: np.ndarray
    visits: np.ndarray
    children: dict[tuple[int, int], "Node"] = field(default_factory=dict)


@dataclass
class SearchResult:
    action: int
    q: np.ndarray
    score_gradient: np.ndarray
    stats: dict


def scheduler_features(node: Node, immediate: np.ndarray, leaf_value: float,
                       depth: int, horizon: int, budget: int, remaining: int,
                       conditioned: bool, allow_stop: bool) -> tuple[np.ndarray, np.ndarray]:
    n = len(node.q)
    count = node.visits
    exploration = np.sqrt(np.log(count.sum() + 2.0) / (count + 1.0))
    # Scores are finite even when B < number of actions; no forced full-width pass.
    base = (node.q + 1.4 * exploration) / .7
    x = np.zeros((n + int(allow_stop), 12))
    x[:n] = np.column_stack([
        node.q, immediate, exploration, 1 / (count + 1),
        count / max(1, count.sum()), node.q - node.q.max(),
        np.full(n, depth / horizon), np.full(n, (horizon - node.t) / horizon),
        np.full(n, leaf_value), np.zeros(n), np.ones(n), node.q * exploration,
    ])
    if allow_stop:
        # STOP has a distinct feature, but shares the return scale with actions.
        x[-1, [6, 7, 8, 9, 10]] = [depth / horizon, (horizon - node.t) / horizon,
                                    leaf_value, 1., 1.]
        base = np.append(base, leaf_value / .7 - 1.)
    b = np.log2(budget + 1.) / 6. if conditioned else 0.
    left = remaining / budget if conditioned else 0.
    return np.concatenate([x, x * b, x * left], axis=1), base


def search(model: SearchModel, leaf: LeafModel, state: int, t: int, budget: int,
           rng: np.random.Generator, method: str = "uct", scheduler: Scheduler | None = None,
           c_uct: float = 1.4, stochastic: bool = True) -> SearchResult:
    """Spend exactly B transition samples; bootstrap interrupted simulations.

    Root always performs a transition, so STOP cannot cause an infinite loop.
    New outcome nodes use the same frozen leaf model in every arm. Traversal
    resumes only on later visits, as in ordinary MCTS. Readout includes unvisited
    actions at their common immediate-reward prior (important for B < N).
    """
    if budget < 1 or not 0 <= t < model.horizon:
        raise ValueError("positive budget and nonterminal time required")
    if method not in {"uct", "uniform", "learned"} or (method == "learned" and scheduler is None):
        raise ValueError("invalid search method or missing scheduler")
    started = time.perf_counter()
    stats = dict(transition_calls=0, new_nodes=1, leaf_calls=0, scheduler_calls=0,
                 stop_calls=0, simulations=0, max_depth=0,
                 calls_by_depth=[0] * (model.horizon - t))
    gradient = np.zeros(36)

    def make_node(s: int, h: int) -> Node:
        return Node(s, h, model.immediate(s).copy(), np.zeros(model.n_actions, dtype=int))

    def value(s: int, h: int) -> float:
        if h >= model.horizon:
            return 0.
        stats["leaf_calls"] += 1
        return leaf.predict(model, s, h)

    root = make_node(state, t)

    def simulate(node: Node, depth: int) -> float:
        nonlocal gradient
        if stats["transition_calls"] >= budget:
            return value(node.state, node.t)
        if method == "learned":
            stop_allowed = depth > 0
            features, base = scheduler_features(
                node, model.immediate(node.state), value(node.state, node.t), depth,
                model.horizon, budget, budget - stats["transition_calls"],
                scheduler.budget_conditioned, stop_allowed)
            a, score = scheduler.choose(features, base, rng, stochastic)
            gradient += score
            stats["scheduler_calls"] += 1
            if a == model.n_actions:
                stats["stop_calls"] += 1
                return value(node.state, node.t)
        elif method == "uniform":
            a = int(rng.integers(model.n_actions))
        else:
            unseen = np.flatnonzero(node.visits == 0)
            # Randomized initialization avoids item-order bias at small budgets.
            if len(unseen):
                a = int(rng.choice(unseen))
            else:
                scores = node.q + c_uct * np.sqrt(np.log(node.visits.sum() + 1) / node.visits)
                a = int(np.argmax(scores))
        reward, terminal, ns = model.step(node.state, a, rng)
        stats["transition_calls"] += 1
        stats["calls_by_depth"][depth] += 1
        stats["max_depth"] = max(stats["max_depth"], depth + 1)
        if terminal or node.t + 1 == model.horizon:
            total = reward
        else:
            key = (a, ns)
            if key not in node.children:
                node.children[key] = make_node(ns, node.t + 1)
                stats["new_nodes"] += 1
                future = value(ns, node.t + 1)
            else:
                future = simulate(node.children[key], depth + 1)
            total = reward + model.gamma * future
        node.visits[a] += 1
        node.q[a] += (total - node.q[a]) / node.visits[a]
        return float(total)

    while stats["transition_calls"] < budget:
        simulate(root, 0)
        stats["simulations"] += 1
    stats["latency_s"] = time.perf_counter() - started
    return SearchResult(int(np.argmax(root.q)), root.q.copy(), gradient, stats)
