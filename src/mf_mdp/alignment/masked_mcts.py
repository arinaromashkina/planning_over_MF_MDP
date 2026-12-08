"""Plan-K (MCTS) restricted to an allowed candidate mask — the H11 replay readout.

Same algorithm as mf_mdp.planning.planners.planK_topk (cosine-prior UCT eq. (10),
closed-form leaf value, discounted return-to-go backprop, best-trajectory readout),
but expansion and leaf candidates are restricted to `allowed` items: in decision
replay only items with an observed test outcome may be shown (H6 E5 protocol), so the
planner must search exactly the feasible set of the greedy/Plan-1 readouts.

Like planners.planK_topk this MCTS is deterministic: selection is argmax-UCT,
expansion is the exact top-l, the leaf value is closed-form (no rollout sampling).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from mf_mdp.mdp import MFState, fold_in, normalize_reward, reward, similarity


@dataclass(frozen=True)
class MaskedMCTSConfig:
    eta: float = 1.0
    gamma: float = 0.9
    c_uct: float = 1.0
    expansion_width: int = 20  # l
    n_simulations: int = 100
    horizon: int = 10  # K


def _candidates(V: np.ndarray, u: np.ndarray, allowed: np.ndarray,
                consumed: tuple[int, ...], l: int) -> np.ndarray:
    """Top-l allowed, not-yet-consumed items by cosine to u (exact)."""
    idx = np.flatnonzero(allowed)
    if len(consumed):
        idx = idx[~np.isin(idx, np.asarray(consumed, dtype=np.int64))]
    if len(idx) == 0:
        return idx
    un = np.linalg.norm(u)
    if un == 0.0:
        return idx[: min(l, len(idx))]
    vn = np.linalg.norm(V[idx], axis=1)
    s = (V[idx] @ u) / np.where(vn == 0.0, 1.0, vn) / un
    l = min(l, len(idx))
    part = np.argpartition(-s, l - 1)[:l]
    return idx[part[np.argsort(-s[part], kind="stable")]]


class _Node:
    __slots__ = ("P", "u", "consumed", "depth", "children", "edge_r", "edge_n",
                 "edge_q", "N")

    def __init__(self, state: MFState, depth: int):
        self.P = state.P
        self.u = state.u
        self.consumed = state.consumed
        self.depth = depth
        self.children: dict[int, _Node] = {}
        self.edge_r: dict[int, float] = {}
        self.edge_n: dict[int, int] = {}
        self.edge_q: dict[int, float] = {}
        self.N = 0

    def state(self) -> MFState:
        return MFState(P=self.P, u=self.u, consumed=self.consumed)

    def uct(self, V: np.ndarray, c_uct: float) -> int:
        log_n = np.log(max(self.N, 2))
        best_a, best_v = -1, -np.inf
        for a in self.children:
            cos = similarity(self.u, V[a], "cos")
            bonus = c_uct * np.sqrt(log_n * (2.0 + cos) / (self.edge_n[a] + 1))
            v = self.edge_q[a] + bonus
            if v > best_v:
                best_v, best_a = v, a
        return best_a


def _leaf_value(V: np.ndarray, node: _Node, allowed: np.ndarray,
                cfg: MaskedMCTSConfig) -> float:
    """Closed-form leaf value: max normalized reward over the node's candidates."""
    best = 0.0
    for b in _candidates(V, node.u, allowed, node.consumed, cfg.expansion_width):
        v = V[b]
        _, _, d_b = fold_in(node.state(), v)
        r_b = reward(node.u, v, d_b, cfg.eta, "cos")
        best = max(best, normalize_reward(r_b, cfg.eta))
    return best


def _expand(V: np.ndarray, node: _Node, allowed: np.ndarray, cfg: MaskedMCTSConfig) -> None:
    for a in _candidates(V, node.u, allowed, node.consumed, cfg.expansion_width):
        v = V[a]
        P_plus, u_plus, delta_s = fold_in(node.state(), v)
        r_norm = normalize_reward(reward(node.u, v, delta_s, cfg.eta, "cos"), cfg.eta)
        child = _Node(MFState(P=P_plus, u=u_plus,
                              consumed=tuple(sorted(node.consumed + (a,)))),
                      node.depth + 1)
        child.N = 1
        node.children[a] = child
        node.edge_r[a] = r_norm
        node.edge_n[a] = 1
        node.edge_q[a] = r_norm + cfg.gamma * _leaf_value(V, child, allowed, cfg)


def masked_mcts_best_action(V: np.ndarray, state: MFState, allowed: np.ndarray,
                            cfg: MaskedMCTSConfig) -> int:
    """Best first action of the best backed-up-Q trajectory; -1 if no candidate."""
    root = _Node(state, 0)
    if len(_candidates(V, state.u, allowed, state.consumed, 1)) == 0:
        return -1
    for _ in range(cfg.n_simulations):
        node = root
        path: list[tuple[_Node, int]] = []
        while node.depth < cfg.horizon:
            if not node.children:
                _expand(V, node, allowed, cfg)
                node.N += 1
                break
            a = node.uct(V, cfg.c_uct)
            child = node.children[a]
            path.append((node, a))
            node.N += 1
            node = child
        G = _leaf_value(V, node, allowed, cfg)
        for parent, a in reversed(path):
            G = parent.edge_r[a] + cfg.gamma * G
            n = parent.edge_n[a]
            parent.edge_q[a] += (G - parent.edge_q[a]) / (n + 1)
            parent.edge_n[a] = n + 1
    if not root.children:
        return -1
    return int(max(root.children, key=lambda x: (root.edge_q[x], root.edge_n[x])))
