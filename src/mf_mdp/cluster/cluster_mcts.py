"""Cluster-level MCTS (H13): Plan-K over K reusable cluster actions.

Same algorithmic form as the paper's Plan-K (cosine-prior UCT eq. (10), closed-form
leaf value, discounted return-to-go backprop, best-trajectory readout), but the
action set is the K taste clusters and actions are REUSABLE (showing another item
from the same cluster is a new action at a deeper node) — there is no consumed set
inside the tree; consumption lives at the item level in the replay retrieval.
Deterministic (argmax UCT, exact expansion, closed-form leaf — no rollout sampling).

Performance note (H13, Amendment 5): expansion and leaf evaluation are VECTORIZED
batch rank-one updates — the per-simulation cost on slow shared vCPUs was ~6.5 ms
unvectorized (1.3 s/pick at nsim=200), which made full-grid server runs infeasible;
the vectorized form does the width-many Sherman-Morrison updates as batched numpy.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from mf_mdp.mdp import normalize_reward, reward


def _batch_fold_in(P, u, Vc):
    """Vectorized optimistic fold-in of many items at once.

    P: (d,d), u: (d,), Vc: (W,d). Returns (P_plus (W,d,d), u_plus (W,d),
    delta_s (W,)) with P_plus[w] = SM(P, Vc[w]) etc. — identical math to
    mf_mdp.mdp.fold_in applied per row.
    """
    Z = Vc @ P                    # (W,d), z_w = P v_w
    tau = np.einsum("ij,ij->i", Vc, Z)
    uTv = Vc @ u
    denom = 1.0 + tau
    P_plus = P[None, :, :] - (Z[:, :, None] * Z[:, None, :]) / denom[:, None, None]
    u_plus = u[None, :] + Z * ((1.0 - uTv) / denom)[:, None]
    delta_s = tau / denom * (1.0 - uTv)
    return P_plus, u_plus, delta_s


@dataclass(frozen=True)
class ClusterMCTSConfig:
    eta: float = 1.0
    gamma: float = 0.9
    c_uct: float = 1.0
    expansion_width: int = 20  # clusters per expansion (<= K)
    n_simulations: int = 100
    horizon: int = 8


class _Node:
    __slots__ = ("P", "u", "depth", "children", "edge_r", "edge_n", "edge_q", "N")

    def __init__(self, P, u, depth):
        self.P = P
        self.u = u
        self.depth = depth
        self.children: dict[int, _Node] = {}
        self.edge_r: dict[int, float] = {}
        self.edge_n: dict[int, int] = {}
        self.edge_q: dict[int, float] = {}
        self.N = 0


def _top_clusters(Gn, u, width, allowed):
    """Top-`width` allowed clusters by cosine to u. Gn: pre-normalized centers."""
    idx = np.flatnonzero(allowed)
    if len(idx) == 0:
        return idx
    un = np.linalg.norm(u)
    if un == 0.0:
        return idx[: min(width, len(idx))]
    s = (Gn[idx] @ u) / un
    w = min(width, len(idx))
    part = np.argpartition(-s, w - 1)[:w]
    return idx[part[np.argsort(-s[part], kind="stable")]]


def _leaf_value(Gn, P, u, allowed, cfg):
    """Closed-form leaf value: max normalized eq. (8) reward over top clusters."""
    idx = _top_clusters(Gn, u, cfg.expansion_width, allowed)
    if len(idx) == 0:
        return 0.0
    _, _, ds = _batch_fold_in(P, u, Gn[idx])
    r = (Gn[idx] @ u) / max(np.linalg.norm(u), 1e-300) + cfg.eta / (1.0 + np.abs(ds))
    return float(np.max(normalize_reward(r, cfg.eta)))


def _expand(Gn, node, allowed, cfg):
    idx = _top_clusters(Gn, node.u, cfg.expansion_width, allowed)
    if len(idx) == 0:
        return
    P_plus, u_plus, ds = _batch_fold_in(node.P, node.u, Gn[idx])
    r = (Gn[idx] @ node.u) / max(np.linalg.norm(node.u), 1e-300) \
        + cfg.eta / (1.0 + np.abs(ds))
    r_norm = normalize_reward(r, cfg.eta)
    for w, c in enumerate(idx):
        child = _Node(P_plus[w], u_plus[w], node.depth + 1)
        child.N = 1
        node.children[int(c)] = child
        node.edge_r[int(c)] = float(r_norm[w])
        node.edge_n[int(c)] = 1
        node.edge_q[int(c)] = float(r_norm[w]) + cfg.gamma * _leaf_value(
            Gn, child.P, child.u, allowed, cfg)


def cluster_mcts_best_action(G, P, u, allowed, cfg: ClusterMCTSConfig) -> int:
    """Best first cluster action by backed-up Q; -1 if no allowed cluster."""
    Gn = G / np.where(np.linalg.norm(G, axis=1, keepdims=True) == 0.0, 1.0,
                      np.linalg.norm(G, axis=1, keepdims=True))
    root = _Node(P, u, 0)
    if len(_top_clusters(Gn, u, 1, allowed)) == 0:
        return -1
    for _ in range(cfg.n_simulations):
        node = root
        path = []
        while node.depth < cfg.horizon:
            if not node.children:
                _expand(Gn, node, allowed, cfg)
                node.N += 1
                break
            log_n = np.log(max(node.N, 2))
            best_a, best_v = -1, -np.inf
            un = np.linalg.norm(node.u)
            for a in node.children:
                cos = float(Gn[a] @ node.u) / un if un > 0 else 0.0
                bonus = cfg.c_uct * np.sqrt(log_n * (2.0 + cos)
                                            / (node.edge_n[a] + 1))
                v = node.edge_q[a] + bonus
                if v > best_v:
                    best_v, best_a = v, a
            path.append((node, best_a))
            node.N += 1
            node = node.children[best_a]
        G_ = _leaf_value(Gn, node.P, node.u, allowed, cfg)
        for parent, a in reversed(path):
            G_ = parent.edge_r[a] + cfg.gamma * G_
            n = parent.edge_n[a]
            parent.edge_q[a] += (G_ - parent.edge_q[a]) / (n + 1)
            parent.edge_n[a] = n + 1
    if not root.children:
        return -1
    return int(max(root.children, key=lambda x: (root.edge_q[x], root.edge_n[x])))
