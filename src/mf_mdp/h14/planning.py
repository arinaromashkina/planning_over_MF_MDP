"""H14 planners on top of the rep world models, plus the true-state oracle.

Policies per representation:
- greedy : argmax_a p̂(y|s,a) * R̂(s,a)             (myopic)
- plan1  : one-step lookahead with pool leaf:
           Q(a) = r̄(a) + γ (1-ĥ(a)) Σ_y p̂(y|s,a) max_{a'∈pool} r̄(a'|s'_y(a))
- planK  : chance-node UCT-MCTS inside the world model; leaf = max r̄ over the
           node pool; fixed simulation budget; readout = argmax backed-up Q.

Oracle (reference, not a rep): true (t, s) + true dynamics — greedy and MCTS-true.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from mf_mdp.h14.world import WorldModel
from mf_mdp.h14.reps import RepState


def _top_l(scores: np.ndarray, l: int) -> np.ndarray:
    l = min(l, len(scores))
    return np.argpartition(scores, -l)[-l:]


class ModelPolicy:
    """greedy / plan1 / planK over one rep's world model."""

    def __init__(self, wm: WorldModel, kind: str = "greedy", l: int = 64,
                 gamma: float = 0.95, nsim: int = 64, depth: int = 8,
                 c_uct: float = 1.4, leaf_pool: int = 32):
        if kind not in ("greedy", "plan1", "planK"):
            raise ValueError(kind)
        self.wm = wm
        self.kind = kind
        self.l = l
        self.gamma = gamma
        self.nsim = nsim
        self.depth = depth
        self.c_uct = c_uct
        self.leaf_pool = leaf_pool

    def candidates(self, st: RepState) -> np.ndarray:
        rbar = self.wm.expected_reward_catalog(st)
        return _top_l(rbar, self.l)

    def act(self, st: RepState, rng: np.random.Generator | None = None) -> int:
        if self.kind == "greedy":
            rbar = self.wm.expected_reward_catalog(st)
            return int(np.argmax(rbar))
        if self.kind == "plan1":
            return self._plan1(st)
        return self._mcts(st, rng or np.random.default_rng(0))

    # ---- plan1 ------------------------------------------------------------
    # Leaf = max over the PARENT candidate pool scored at the child state (the
    # standard narrow-leaf approximation; full-catalog leaves per (a, y) would be
    # 2*l catalog matmuls per step, which kills the large-N cells).

    def _plan1(self, st: RepState) -> int:
        wm = self.wm
        cands = self.candidates(st)
        p_a = wm.p_items(st, cands)
        R_a = wm.R_items(st, cands)
        h_a = wm.h_items(st, cands)
        rbar = p_a * R_a
        best_v, best_a = -np.inf, int(cands[0])
        for a, pa, ha, rb in zip(cands, p_a, h_a, rbar):
            q = rb
            cont = self.gamma * (1.0 - ha)
            if cont > 1e-9:
                v_leaf = 0.0
                for y in (0, 1):
                    py = pa if y == 1 else 1.0 - pa
                    if py < 1e-9:
                        continue
                    s2 = wm.transition(st, int(a), y == 1)
                    rbar2 = wm.p_items(s2, cands) * wm.R_items(s2, cands)
                    v_leaf += py * float(rbar2.max())
                q += cont * v_leaf
            if q > best_v:
                best_v, best_a = q, int(a)
        return best_a

    # ---- MCTS ---------------------------------------------------------------

    def _leaf_value(self, st: RepState) -> float:
        rbar = self.wm.expected_reward_catalog(st)
        pool = _top_l(rbar, self.leaf_pool)
        return float(rbar[pool].max())

    def _simulate(self, node: dict, st: RepState, depth: int,
                  rng: np.random.Generator) -> float:
        wm = self.wm
        node["N"] = node.get("N", 0) + 1
        if depth >= self.depth:
            return self._leaf_value(st)
        children = node.setdefault("children", {})
        if not children:
            for a in self.candidates(st):
                children[int(a)] = {"N": 0, "Q": 0.0, "out": {}}
            if not children:
                return 0.0
            return self._leaf_value(st)
        # UCT over actions
        log_n = np.log(max(node["N"], 2))
        best_a, best_v = None, -np.inf
        for a, ch in children.items():
            v = ch["Q"] + self.c_uct * np.sqrt(log_n / max(ch["N"], 1))
            if v > best_v:
                best_v, best_a = v, a
        ch = children[best_a]
        p = float(wm.p_items(st, np.array([best_a]))[0])
        r_eng = float(wm.R_items(st, np.array([best_a]))[0])
        h = float(wm.h_items(st, np.array([best_a]))[0])
        y = 1 if rng.random() < p else 0
        r = p * r_eng  # expected immediate value under the model
        if rng.random() < h:
            g = r
        else:
            key = (best_a, y)
            out_node = ch["out"].setdefault(key, {})
            s2 = wm.transition(st, best_a, y == 1)
            g = r + self.gamma * self._simulate(out_node, s2, depth + 1, rng)
        ch["N"] += 1
        ch["Q"] += (g - ch["Q"]) / ch["N"]
        return g

    def _mcts(self, st: RepState, rng: np.random.Generator) -> int:
        root: dict = {"N": 0, "children": {}}
        for _ in range(self.nsim):
            self._simulate(root, st, 0, rng)
        children = root["children"]
        if not children:
            return int(self.candidates(st)[0])
        return max(children, key=lambda a: children[a]["Q"])


# ------------------------------------------------------------------ oracle

class TrueStatePolicy:
    """Oracle policies on the TRUE (t, s): greedy-true and MCTS-true (reference)."""

    def __init__(self, env, kind: str = "greedy", eps: float = 0.0, top_cats: int = 5,
                 per_cat: int = 2, q_cats: int = 2, nsim: int = 256, depth: int = 12,
                 gamma: float | None = None, c_uct: float = 1.4, seed: int = 0):
        self.env = env
        self.kind = kind
        self.eps = eps
        self.top_cats = top_cats
        self.per_cat = per_cat
        self.q_cats = q_cats
        self.nsim = nsim
        self.depth = depth
        self.gamma = gamma if gamma is not None else env.cfg.gamma
        self.c_uct = c_uct
        self.rng = np.random.default_rng(seed)

    def _candidates(self, t, s):
        return self.env.behavior_candidates(t[None, :], s[None, :],
                                            self.top_cats, self.per_cat,
                                            self.q_cats)[0]

    def act(self, t: np.ndarray, s: np.ndarray, tb: np.ndarray | None = None) -> int:
        tb = t if tb is None else tb
        pool = self._candidates(t, s)
        if self.kind == "greedy":
            vals = self.env.expected_reward_pool(t[None, :], s[None, :], pool[None, :])[0]
            best = pool[int(np.argmax(vals))]
            if self.eps > 0 and self.rng.random() < self.eps:
                best = int(self.rng.integers(0, self.env.cfg.n_items))
            return int(best)
        if self.kind == "plan1":
            return self._plan1_true(t, s, tb, pool)
        return self._mcts(t, s, tb, pool)

    def _plan1_true(self, t: np.ndarray, s: np.ndarray, tb: np.ndarray,
                    pool: np.ndarray) -> int:
        """One-step lookahead on TRUE dynamics (greedy-vs-optimal tension probe)."""
        env = self.env
        c = env.cfg
        vals = env.expected_reward_pool(t[None, :], s[None, :], pool[None, :])[0]
        best_v, best_a = -np.inf, int(pool[0])
        dt = float(np.exp(0.5 * c.dt_sigma ** 2))
        for a, rb in zip(pool, vals):
            cat_a = int(env.cat[a])
            p = float(env.engagement_prob(t[None, :], s[None, :], np.array([a]))[0])
            r_eng = env.q[a] * t[cat_a] * (1.0 - c.sat_kappa * s[cat_a])
            haz = 1.0 / (1.0 + np.exp(-np.clip(c.term_c0 - c.term_c1 * (p * r_eng), -30, 30)))
            q = rb
            cont = self.gamma * (1.0 - haz)
            if cont > 1e-9:
                s_dec = s * np.exp(-dt / c.rec_tau)
                leaf = 0.0
                for y in (0, 1):
                    py = p if y == 1 else 1.0 - p
                    if py < 1e-9:
                        continue
                    t2 = env.taste_transition(t[None, :], np.array([cat_a]),
                                              np.array([bool(y)]), np.array([dt]),
                                              tb[None, :])[0]
                    s2 = s_dec.copy() if y == 1 else s_dec
                    if y == 1:
                        s2[cat_a] += c.sat_boost
                    pool2 = self._candidates(t2, s2)
                    v2 = env.expected_reward_pool(t2[None, :], s2[None, :], pool2[None, :])[0]
                    leaf += py * float(v2.max())
                q += cont * leaf
            if q > best_v:
                best_v, best_a = q, int(a)
        return best_a

    def _mcts(self, t, s, tb, pool) -> int:
        root: dict = {"N": 0, "children": {}}
        for _ in range(self.nsim):
            self._sim(root, t, s, tb, 0)
        return max(root["children"], key=lambda a: root["children"][a]["Q"])

    def _leaf(self, t, s) -> float:
        pool = self._candidates(t, s)
        vals = self.env.expected_reward_pool(t[None, :], s[None, :], pool[None, :])[0]
        return float(vals.max())

    def _sim(self, node, t, s, tb, depth) -> float:
        env = self.env
        node["N"] = node.get("N", 0) + 1
        if depth >= self.depth:
            return self._leaf(t, s)
        children = node.setdefault("children", {})
        if not children:
            for a in self._candidates(t, s):
                children[int(a)] = {"N": 0, "Q": 0.0, "out": {}}
            return self._leaf(t, s)
        log_n = np.log(max(node["N"], 2))
        best_a, best_v = None, -np.inf
        for a, ch in children.items():
            v = ch["Q"] + self.c_uct * np.sqrt(log_n / max(ch["N"], 1))
            if v > best_v:
                best_v, best_a = v, a
        ch = children[best_a]
        p = float(env.engagement_prob(t[None, :], s[None, :], np.array([best_a]))[0])
        rbar = float(env.expected_reward_pool(t[None, :], s[None, :],
                                              np.array([[best_a]]))[0, 0])
        c = env.cfg
        cat_a = int(env.cat[best_a])
        r_eng = env.q[best_a] * t[cat_a] * (1.0 - c.sat_kappa * s[cat_a])
        haz = 1.0 / (1.0 + np.exp(-np.clip(c.term_c0 - c.term_c1 * (p * r_eng), -30, 30)))
        y = 1 if self.rng.random() < p else 0
        r = rbar
        if self.rng.random() < haz:
            g = r
        else:
            dt = float(np.exp(0.5 * c.dt_sigma ** 2))
            s2 = s * np.exp(-dt / c.rec_tau)
            t2 = env.taste_transition(t[None, :], np.array([cat_a]),
                                      np.array([bool(y)]), np.array([dt]),
                                      tb[None, :])[0]
            if y == 1:
                s2 = s2.copy()
                s2[cat_a] += c.sat_boost
            key = (best_a, y)
            out_node = ch["out"].setdefault(key, {})
            g = r + self.gamma * self._sim(out_node, t2, s2, tb, depth + 1)
        ch["N"] += 1
        ch["Q"] += (g - ch["Q"]) / ch["N"]
        return g
