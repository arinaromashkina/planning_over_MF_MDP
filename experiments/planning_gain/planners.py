"""Optimistic planning controls on fixed factors; no feedback labels enter search."""
from __future__ import annotations

from dataclasses import dataclass, field
import numpy as np

from mf_mdp.mdp import MFState
from mf_mdp.study.metrics import stable_rank


@dataclass(frozen=True)
class RewardConfig:
    sim: str = "cos"
    transition: str = "matched"
    alpha: float = 5.
    eta: float = 0.
    timing: str = "pre"

    @property
    def update_weights(self):
        if self.transition == "unit":
            return 1., 1.
        if self.transition == "matched":
            return self.alpha, 1 + self.alpha
        raise ValueError(self.transition)


def transition(state: MFState, v: np.ndarray, item: int, cfg: RewardConfig) -> MFState:
    assert item not in state.consumed
    delta, kappa = cfg.update_weights
    z = state.P @ v
    denominator = 1 + delta * float(v @ z)
    assert denominator > 0
    P = state.P - delta * np.outer(z, z) / denominator
    u = state.u + z * (kappa - delta * float(state.u @ v)) / denominator
    return MFState(P, u, (*state.consumed, int(item)))


class Catalog:
    def __init__(self, V: np.ndarray, pool: np.ndarray, root: MFState):
        self.V = np.asarray(V, dtype=np.float64)
        self.pool = np.setdiff1d(pool, root.consumed)
        self.W = np.ascontiguousarray(self.V[self.pool])
        self.norms = np.linalg.norm(self.V, axis=1)
        self.normalized = self.W / np.maximum(self.norms[self.pool, None], 1e-30)
        self.root_consumed = len(root.consumed)

    def scores(self, state, sim):
        chosen = state.consumed[self.root_consumed:]
        mask = ~np.isin(self.pool, chosen)
        values = (self.W if sim == "dot" else self.normalized) @ state.u
        if sim == "cos":
            values /= max(np.linalg.norm(state.u), 1e-30)
        return self.pool[mask], values[mask]

    def candidates(self, state, cfg, width):
        ids, scores = self.scores(state, cfg.sim)
        return np.asarray(stable_rank(ids, scores, width), dtype=np.int64)

    def values(self, state, items, cfg):
        W = self.V[items]
        Z = W @ state.P
        leverage = np.einsum("ij,ij->i", W, Z)
        dot = W @ state.u
        delta, kappa = cfg.update_weights
        step = (kappa - delta * dot) / (1 + delta * leverage)
        self_shift = leverage * step
        relevance = dot if cfg.timing == "pre" else dot + self_shift
        if cfg.sim == "cos":
            norm = np.linalg.norm(state.u) if cfg.timing == "pre" else np.linalg.norm(state.u[None, :] + Z * step[:, None], axis=1)
            relevance = relevance / np.maximum(self.norms[items] * norm, 1e-30)
        return relevance + cfg.eta / (1 + np.abs(self_shift))


def greedy(catalog, root, cfg, horizon=10, width=20, gamma=.95):
    state, ranking, value = root, [], 0.
    for depth in range(horizon):
        ids = catalog.candidates(state, cfg, width)
        if not len(ids):
            break
        rewards = catalog.values(state, ids, cfg)
        j = int(np.argmax(rewards))
        value += gamma ** depth * float(rewards[j])
        item = int(ids[j])
        ranking.append(item)
        state = transition(state, catalog.V[item], item, cfg)
    return ranking, value


def beam_search(catalog, root, cfg, beam_width=8, width=20, horizon=10, gamma=.95):
    beam = [(0., (), root)]
    for depth in range(horizon):
        proposals = []
        for value, path, state in beam:
            ids = catalog.candidates(state, cfg, width)
            rewards = catalog.values(state, ids, cfg)
            for item, reward in zip(ids, rewards):
                proposals.append((value + gamma ** depth * float(reward), (*path, int(item)), state, int(item)))
        if not proposals:
            break
        proposals.sort(key=lambda row: (-row[0], row[1]))
        beam = [(value, path, transition(parent, catalog.V[item], item, cfg))
                for value, path, parent, item in proposals[:beam_width]]
    return list(beam[0][1]), {"objective": beam[0][0], "searched_length": len(beam[0][1]), "tail_length": 0}


@dataclass
class Node:
    state: MFState
    depth: int
    visits: int = 0
    items: np.ndarray | None = None
    rewards: np.ndarray | None = None
    prior: np.ndarray | None = None
    counts: np.ndarray | None = None
    q: np.ndarray | None = None
    children: dict = field(default_factory=dict)


def mcts(catalog, root_state, cfg, simulations=128, width=10, c_uct=.1, horizon=10, gamma=.95):
    """Complete greedy rollout at each leaf: all root returns cover the same horizon."""
    root = Node(root_state, 0)
    root_ids = catalog.candidates(root_state, cfg, width)
    scale = max(1., float(np.max(np.abs(catalog.values(root_state, root_ids, cfg))))) if len(root_ids) else 1.

    def expand(node):
        if node.items is not None:
            return
        node.items = catalog.candidates(node.state, cfg, width)
        node.rewards = catalog.values(node.state, node.items, cfg) / scale
        W = catalog.V[node.items]
        cosine = (W @ node.state.u) / np.maximum(catalog.norms[node.items] * np.linalg.norm(node.state.u), 1e-30)
        node.prior = 2 + np.clip(cosine, -1, 1)
        node.counts = np.zeros(len(node.items), dtype=np.int64)
        node.q = np.zeros(len(node.items))

    max_depth = 0
    for _ in range(simulations):
        node, path = root, []
        while node.depth < horizon:
            expand(node)
            if not len(node.items):
                break
            unseen = np.flatnonzero(node.counts == 0)
            if len(unseen):
                j = int(unseen[np.argmax(node.rewards[unseen])])
            else:
                bonus = c_uct * np.sqrt(np.log(max(1, node.visits)) * node.prior / (node.counts + 1))
                j = int(np.argmax(node.q + bonus))
            path.append((node, j))
            fresh = j not in node.children
            if fresh:
                item = int(node.items[j])
                node.children[j] = Node(transition(node.state, catalog.V[item], item, cfg), node.depth + 1)
            node = node.children[j]
            if fresh:
                break
        max_depth = max(max_depth, node.depth)
        _, G = greedy(catalog, node.state, cfg, horizon - node.depth, width, gamma)
        G /= scale
        node.visits += 1
        for parent, j in reversed(path):
            G = parent.rewards[j] + gamma * G
            parent.counts[j] += 1
            parent.q[j] += (G - parent.q[j]) / parent.counts[j]
            parent.visits += 1
    node, result = root, []
    while node.children and len(result) < horizon:
        j = max(node.children, key=lambda x: (node.q[x], node.counts[x], -int(node.items[x])))
        result.append(int(node.items[j]))
        node = node.children[j]
    length = len(result)
    tail, _ = greedy(catalog, node.state, cfg, horizon - length, width, gamma)
    result.extend(tail)
    return result, {"root_visits": root.visits, "searched_length": length,
                    "tail_length": len(tail), "max_depth": max_depth, "reward_scale": scale,
                    "root_best_q": float(max(root.q[root.counts > 0])) if root.q is not None and np.any(root.counts > 0) else 0.}
