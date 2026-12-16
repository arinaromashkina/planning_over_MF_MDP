"""Isolated diagnostics for the 2607.02115v2 replication.

This does not change historical experiment implementations. Unreported choices
are specified in research/reproduction/PROTOCOL.md, not attributed to the paper.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from mf_mdp.mdp import MFState, transitioned
from mf_mdp.study.metrics import stable_rank


@dataclass
class Split:
    train: np.ndarray
    valid: dict[int, np.ndarray]
    test: dict[int, np.ndarray]
    histories: dict[int, np.ndarray]
    metadata: dict


def split_events(events: np.ndarray, protocol: str, n: int = 5) -> Split:
    """Split [user,item,timestamp] positives; timestamp ties retain input order.

    LLN reserves n validation and n test events, minimum training history 3.
    GTS uses global positive-event 80/90% timestamp quantiles with whole ties.
    Non-evaluation users' available training events are retained for MF.
    """
    histories, valid, test = {}, {}, {}
    train = []
    order = np.lexsort((np.arange(len(events)), events[:, 2], events[:, 0]))
    sorted_events = events[order]
    groups = np.split(sorted_events, np.flatnonzero(np.diff(sorted_events[:, 0])) + 1)
    meta = {"protocol": protocol, "n": n if protocol == "lln" else None}
    if protocol == "gts":
        t1, t2 = np.quantile(events[:, 2], [.8, .9]).astype(np.int64)
        if t1 >= t2:
            raise ValueError("Global timestamp cutoffs must differ")
        meta.update(train_cutoff=int(t1), valid_cutoff=int(t2))
    elif protocol != "lln" or n < 1:
        raise ValueError("Expected lln with positive n, or gts")
    for group in groups:
        user = int(group[0, 0])
        if protocol == "lln":
            if len(group) < 2 * n + 3:
                # Reserve holdouts even for ineligible users; never train on them.
                a, b = max(0, len(group) - 2 * n), max(0, len(group) - n)
            else:
                a, b = len(group) - 2 * n, len(group) - n
            tr, va, te = group[:a], group[a:b], group[b:]
        else:
            tr = group[group[:, 2] <= t1]
            va = group[(group[:, 2] > t1) & (group[:, 2] <= t2)]
            te = group[group[:, 2] > t2]
        train.extend(tr[:, :2].tolist())
        histories[user] = tr[:, 1]
        if len(tr) >= 3 and len(va):
            valid[user] = va[:, 1]
        if len(tr) >= 3 and len(te):
            test[user] = te[:, 1]
        # Keep validation events for the future test root, even if not eligible
        # for validation evaluation. Evaluation eligibility is handled separately.
        meta.setdefault("validation_history", {})[user] = va[:, 1].tolist()
    pairs = np.asarray(train, dtype=np.int64).reshape(-1, 2)
    return Split(pairs, valid, test, histories, meta)


def initial_state(V: np.ndarray, history: np.ndarray, alpha: float,
                  lam: float, convention: str, gram: np.ndarray | None = None) -> MFState:
    """Paper eq.2 versus the archive's history-only unit-weight ridge solve."""
    history = np.unique(history).astype(np.int64)
    H = V[history]
    A = lam * np.eye(V.shape[1])
    if convention == "paper":
        A += (V.T @ V if gram is None else gram) + alpha * (H.T @ H)
        b = (1 + alpha) * H.sum(0)
    elif convention == "archive_history":
        A += H.T @ H
        b = H.sum(0)
    else:
        raise ValueError(convention)
    P = np.linalg.inv(A)
    return MFState(P, P @ b, tuple(history.tolist()))


class Catalog:
    def __init__(self, V: np.ndarray):
        self.V = V
        self.norms = np.linalg.norm(V, axis=1)
        self.active = np.flatnonzero(self.norms > 0)

    def available(self, state: MFState) -> np.ndarray:
        return np.setdiff1d(self.active, state.consumed, assume_unique=True)

    def scores(self, state: MFState, items: np.ndarray, sim: str) -> np.ndarray:
        dot = self.V[items] @ state.u
        if sim == "dot":
            return dot
        if sim != "cos":
            raise ValueError(sim)
        return dot / np.maximum(self.norms[items] * np.linalg.norm(state.u), 1e-30)

    def candidates(self, state: MFState, width: int) -> np.ndarray:
        ids = self.available(state)
        return np.asarray(stable_rank(ids, self.scores(state, ids, "cos"), width), dtype=np.int64)

    def values(self, state: MFState, items: np.ndarray, sim: str,
               eta: float, timing: str = "pre") -> np.ndarray:
        """Vectorized unit fold-in, with pre/post relevance ambiguity explicit."""
        W = self.V[items]
        Z = W @ state.P
        leverage = np.einsum("ij,ij->i", W, Z)
        dot = W @ state.u
        step = (1 - dot) / (1 + leverage)
        delta = leverage * step
        if timing == "pre":
            relevance = self.scores(state, items, sim)
        elif timing == "post":
            post = state.u[None, :] + Z * step[:, None]
            relevance = dot + delta
            if sim == "cos":
                relevance = relevance / np.maximum(np.linalg.norm(post, axis=1) * self.norms[items], 1e-30)
            elif sim != "dot":
                raise ValueError(sim)
        else:
            raise ValueError(timing)
        return relevance + eta / (1 + np.abs(delta))


@dataclass(frozen=True)
class SearchConfig:
    simulations: int = 128
    width: int = 20
    horizon: int = 10
    gamma: float = .95
    c_uct: float = .3
    eta: float = .1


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
    children: dict[int, Node] = field(default_factory=dict)


def search(catalog: Catalog, state: MFState, cfg: SearchConfig) -> tuple[list[int], dict]:
    """Cosine-prior UCT, pre-action reward, return-to-go and Q path readout.

    Lazy child construction; one sample per simulation, no synthetic visits.
    Leaf is one-step max reward; exactly zero at terminal horizon. Scores are
    normalized by (r+1)/(2+eta). Greedy tail completes an unexpanded Q path.
    """
    if cfg.horizon < 1 or cfg.width < 1 or cfg.simulations < 1 or cfg.eta < 0:
        raise ValueError("Positive horizon, width, budget and nonnegative eta required")
    root = Node(state, 0)

    def expand(node):
        if node.items is None:
            node.items = catalog.candidates(node.state, cfg.width)
            r = catalog.values(node.state, node.items, "cos", cfg.eta)
            node.rewards = (r + 1) / (2 + cfg.eta)
            node.prior = 2 + np.clip(catalog.scores(node.state, node.items, "cos"), -1, 1)
            node.counts = np.zeros(len(r), dtype=np.int64)
            node.q = np.zeros(len(r))

    def leaf(node):
        if node.depth >= cfg.horizon:
            return 0.
        expand(node)
        return float(np.max(node.rewards)) if len(node.items) else 0.

    max_depth = 0
    for _ in range(cfg.simulations):
        node, path = root, []
        while node.depth < cfg.horizon:
            expand(node)
            if not len(node.items):
                break
            unseen = np.flatnonzero(node.counts == 0)
            if len(unseen):
                j = int(unseen[np.argmax(node.rewards[unseen])])
            else:
                bonus = cfg.c_uct * np.sqrt(np.log(max(1, node.visits)) * node.prior / (node.counts + 1))
                j = int(np.argmax(node.q + bonus))
            path.append((node, j))
            new_child = j not in node.children
            if new_child:
                item = int(node.items[j])
                child_state, _ = transitioned(node.state, catalog.V[item], item)
                node.children[j] = Node(child_state, node.depth + 1)
            node = node.children[j]
            if new_child:
                break
        max_depth = max(max_depth, node.depth)
        G = leaf(node)
        node.visits += 1
        for parent, j in reversed(path):
            G = parent.rewards[j] + cfg.gamma * G
            parent.counts[j] += 1
            parent.q[j] += (G - parent.q[j]) / parent.counts[j]
            parent.visits += 1

    node, recs = root, []
    while node.children and len(recs) < cfg.horizon:
        j = max(node.children, key=lambda x: (node.q[x], node.counts[x], -int(node.items[x])))
        recs.append(int(node.items[j]))
        node = node.children[j]
    searched_length = len(recs)
    tail_state = node.state
    while len(recs) < cfg.horizon:
        items = catalog.candidates(tail_state, cfg.width)
        if not len(items):
            break
        item = int(items[np.argmax(catalog.values(tail_state, items, "cos", cfg.eta))])
        recs.append(item)
        tail_state, _ = transitioned(tail_state, catalog.V[item], item)
    return recs, {"root_visits": root.visits, "max_depth": max_depth,
                  "searched_length": searched_length, "tail_length": len(recs) - searched_length}
