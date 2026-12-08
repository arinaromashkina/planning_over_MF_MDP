"""Env-F: large-scale satiation-recovery recommendation environment (H14).

Generative model (docs/H14_REPRESENTATION_SUFFICIENCY_DESIGN.md):

- Catalog: N items, C categories. Category centers mu_c on the unit sphere; item
  embedding v_i = normalize(mu_{c(i)} + spread * xi), quality q_i observable.
- True user state: category taste t (simplex over C, concentrated on a few dominant
  categories) + per-category satiation s_c >= 0 (short-term).
- Taste dynamics (assimilation/investment): on consume, t drifts toward the
  consumed category (+taste_alpha_pos), on skip slightly away (taste_alpha_neg),
  with pull back to the user's baseline taste at rate taste_drift. This is what
  makes myopic play suboptimal: building taste in a high-quality category pays off
  later while satiation taxes now. (Pilot finding: satiation-recovery alone with
  static taste gives ZERO greedy-vs-optimal tension — plan1-true == greedy-true.)
- Time gap dt ~ LogNormal(0, dt_sigma) between events; satiation decays
  s *= exp(-dt / rec_tau).
- Engagement: y ~ Bernoulli(sigmoid(a * (t_{c(i)} - theta0) + b * (q_i - 0.5)
  - sat_beta * s_{c(i)} + eps)), eps ~ N(0, obs_noise).
- Reward on engage: r = q_i * t_{c(i)} * (1 - sat_kappa * s_{c(i)}); skip -> 0.
- Termination after each step: h(r) = sigmoid(c0 - c1 * r) (low-value streaks end
  the session). Horizon H, discount gamma.

The MF posterior folds in engaged items only (paper semantics); the order in which
categories were consumed, the skipped exposures, and the current position in the
satiation-recovery cycle are invisible to (P, u) — the aliased degrees of freedom
H14 studies. The stationary arm (sat_beta = sat_kappa = taste alphas = 0) is the
mandatory negative control: all representations must coincide there.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class EnvFConfig:
    n_items: int = 200_000
    n_categories: int = 50
    dim: int = 32
    horizon: int = 24
    gamma: float = 0.95
    item_spread: float = 0.35
    quality_lo: float = 0.2
    quality_hi: float = 1.0
    n_taste_cats: int = 5
    taste_floor: float =  0.02  # uniform floor mass on non-dominant categories
    eng_a: float = 3.0
    eng_theta0: float = 0.45
    eng_b: float = 2.0
    sat_beta: float = 1.6  # engagement suppression per unit satiation (0 -> no satiation)
    sat_boost: float = 1.0  # satiation increment on engage
    sat_kappa: float = 0.2  # reward suppression per unit satiation
    rec_tau: float = 8.0  # satiation recovery time constant (mean dt = 1)
    # taste dynamics (assimilation/investment): on consume, taste drifts toward the
    # consumed category (taste_alpha_pos), on skip slightly away; pull back to the
    # user's baseline taste at rate taste_drift. This is what makes myopic play
    # suboptimal: a few consumptions flip a cold category to a high-value harvest
    # field, which only lookahead captures. Pilot finding: with weak assimilation
    # (0.12) the termination hazard kills investment sessions before the payoff;
    # satiation-recovery alone (static taste) gives ZERO greedy-vs-optimal tension
    # (plan1-true == greedy-true in the 2026-12-08 pilot).
    taste_alpha_pos: float = 0.4
    taste_alpha_neg: float = -0.02
    taste_drift: float = 0.03
    dt_sigma: float = 0.5  # lognormal sigma of inter-event gaps
    obs_noise: float = 0.3  # per-step latent logit noise (irreducible model error)
    term_c0: float = -3.0
    term_c1: float = 1.5
    seed: int = 0


def _sigmoid(x: np.ndarray | float) -> np.ndarray | float:
    return 1.0 / (1.0 + np.exp(-np.clip(x, -30.0, 30.0)))


# Gauss-Hermite (probabilists') quadrature for E_eps[sigmoid(x + sigma*eps)], eps ~ N(0,1):
# E[f(eps)] = (1/sqrt(2pi)) * int f(x) e^{-x^2/2} dx ~= sum_i w_i f(n_i),  sum(w) = 1.
_GH_NODES, _GH_W = np.polynomial.hermite_e.hermegauss(16)
_GH_W = _GH_W / np.sqrt(2.0 * np.pi)
# broadcast grid for (..., 1) base + sigma * nodes
_NOISE_GRID = _GH_NODES  # callers scale by sigma and weight by _GH_W


class EnvF:
    """Vectorized batch environment. All randomness through supplied rngs."""

    def __init__(self, cfg: EnvFConfig = EnvFConfig()):
        self.cfg = cfg
        rng = np.random.default_rng(cfg.seed)
        C, d, N = cfg.n_categories, cfg.dim, cfg.n_items
        # Category centers: random orthonormal-ish set, normalized.
        mu = rng.normal(0.0, 1.0, (C, d))
        mu /= np.linalg.norm(mu, axis=1, keepdims=True)
        self.cat_centers = mu
        # Items: round-robin category assignment with jitter, embeddings near centers.
        cat = np.arange(N) % C
        rng.shuffle(cat)
        V = mu[cat] + cfg.item_spread * rng.normal(0.0, 1.0, (N, d))
        V /= np.linalg.norm(V, axis=1, keepdims=True)
        self.V = V.astype(np.float64)
        self.cat = cat.astype(np.int64)
        self.q = rng.uniform(cfg.quality_lo, cfg.quality_hi, N)
        # Per-category items sorted by quality (descending) — exact true-greedy helper.
        self.cat_top_items: list[np.ndarray] = []
        for c in range(C):
            self.cat_top_items.append(np.flatnonzero(self.cat == c))
        # User-independent quality machinery, built ONCE (behavior_candidates is
        # called ~10^5-10^6 times per run — rebuilding per call was the flagship
        # bottleneck, found by py-spy 2026-12-08).
        pad = max(len(x) for x in self.cat_top_items)
        qmat = np.full((C, pad), -1.0)
        for c in range(C):
            items_c = self.cat_top_items[c]
            qmat[c, : len(items_c)] = self.q[items_c]
        self._pad = pad
        self._qmat = qmat
        self._order = np.argsort(-qmat, axis=1)  # (C, pad) rank -> position
        self._cat_max_q = qmat.max(axis=1)       # (C,)
        self._rank_cache: dict[int, np.ndarray] = {}

    def _best_by_rank(self, per_cat: int) -> np.ndarray:
        if per_cat not in self._rank_cache:
            out = np.empty((self.cfg.n_categories, per_cat), dtype=np.int64)
            for c in range(self.cfg.n_categories):
                items_c = self.cat_top_items[c]
                out[c] = items_c[self._order[c, :per_cat]]
            self._rank_cache[per_cat] = out
        return self._rank_cache[per_cat]

    # ---- user state -----------------------------------------------------

    def sample_taste(self, n_users: int, rng: np.random.Generator) -> np.ndarray:
        """(n_users, C) simplex: concentrated mass on n_taste_cats categories + floor."""
        cfg = self.cfg
        C = cfg.n_categories
        t = np.full((n_users, C), cfg.taste_floor / max(C - cfg.n_taste_cats, 1))
        dom = np.argsort(rng.random((n_users, C)), axis=1)[:, -cfg.n_taste_cats:]
        w = rng.dirichlet(np.full(cfg.n_taste_cats, 2.0), size=n_users)
        w *= 1.0 - cfg.taste_floor
        rows = np.repeat(np.arange(n_users), cfg.n_taste_cats)
        t[rows, dom.ravel()] = w.ravel()
        return t

    def zero_satiation(self, n_users: int) -> np.ndarray:
        return np.zeros((n_users, self.cfg.n_categories))

    # ---- dynamics --------------------------------------------------------

    def engagement_logit(self, t: np.ndarray, s: np.ndarray, items: np.ndarray) -> np.ndarray:
        """Exact latent logit (without per-step noise), vectorized over rows of t/s."""
        cfg = self.cfg
        c = self.cat[items]
        return cfg.eng_a * (t[np.arange(len(items)), c] - cfg.eng_theta0) \
            + cfg.eng_b * (self.q[items] - 0.5) - cfg.sat_beta * s[np.arange(len(items)), c]

    def engagement_prob(self, t: np.ndarray, s: np.ndarray, items: np.ndarray) -> np.ndarray:
        """Noise-averaged engagement probability E_eps[sigmoid(logit + eps)].

        Gauss-Hermite quadrature (deterministic, shared by all callers — the true
        planner and the oracle use the same smoothed quantity).
        """
        cfg = self.cfg
        base = self.engagement_logit(t, s, items)
        if cfg.obs_noise <= 0:
            return _sigmoid(base)
        return (_GH_W * _sigmoid(base[..., None] + cfg.obs_noise * _NOISE_GRID)).sum(axis=-1)

    def expected_reward(self, t: np.ndarray, s: np.ndarray, items: np.ndarray) -> np.ndarray:
        """E[r | s, a] over engagement noise (0 on skip)."""
        cfg = self.cfg
        c = self.cat[items]
        p = self.engagement_prob(t, s, items)
        r_eng = self.q[items] * t[np.arange(len(items)), c] \
            * (1.0 - cfg.sat_kappa * s[np.arange(len(items)), c])
        return p * r_eng

    def step(self, t: np.ndarray, s: np.ndarray, items: np.ndarray,
             rng: np.random.Generator, tb: np.ndarray | None = None):
        """One vectorized step for a batch of users.

        Returns (r, terminated, s_next, t_next, engaged, dt). Satiation used for
        p and r is the pre-update level; then it decays over dt and (on engage)
        receives the boost. Taste evolves by assimilation toward the consumed
        category (tb = per-user baseline taste anchor for the drift; defaults to
        the current t, i.e. no drift).
        """
        cfg = self.cfg
        n = len(items)
        dt = np.exp(rng.normal(0.0, cfg.dt_sigma, n))
        s = s * np.exp(-dt / cfg.rec_tau)[:, None]
        c = self.cat[items]
        rows = np.arange(n)
        eps = rng.normal(0.0, cfg.obs_noise, n) if cfg.obs_noise > 0 else 0.0
        p = _sigmoid(self.engagement_logit(t, s, items) + eps)
        engaged = rng.random(n) < p
        r = np.where(engaged,
                     self.q[items] * t[rows, c] * (1.0 - cfg.sat_kappa * s[rows, c]),
                     0.0)
        term = rng.random(n) < _sigmoid(cfg.term_c0 - cfg.term_c1 * r)
        s_next = s.copy()
        s_next[rows[engaged], c[engaged]] += cfg.sat_boost
        t_next = self.taste_transition(t, c, engaged, dt, tb if tb is not None else t)
        return r, term, s_next, t_next, engaged, dt

    def taste_transition(self, t: np.ndarray, cats: np.ndarray,
                         engaged: np.ndarray, dt: np.ndarray,
                         tb: np.ndarray) -> np.ndarray:
        """Assimilation: t <- clip(t + pull*(tb - t) + alpha(y)*onehot_c), renormalized."""
        cfg = self.cfg
        if cfg.taste_alpha_pos == 0.0 and cfg.taste_alpha_neg == 0.0 \
                and cfg.taste_drift == 0.0:
            return t
        pull = 1.0 - np.exp(-dt * cfg.taste_drift) if cfg.taste_drift > 0 \
            else np.zeros_like(dt)
        alpha = np.where(engaged, cfg.taste_alpha_pos, cfg.taste_alpha_neg)
        t2 = t + pull[:, None] * (tb - t)
        rows = np.arange(len(cats))
        t2[rows, cats] += alpha
        t2 = np.clip(t2, 0.0, None)
        return t2 / t2.sum(axis=1, keepdims=True)

    # ---- behavior policy (logger) -----------------------------------------

    def behavior_candidates(self, t: np.ndarray, s: np.ndarray, top_cats: int = 5,
                            per_cat: int = 2, q_cats: int = 0) -> np.ndarray:
        """True-state-aware candidate pool: top categories by immediate value plus
        (optionally) the categories holding the best-quality items — the latter is
        what makes investment targets reachable for planners (the greedy pool by
        (t - beta*s) never contains cold high-q categories).

        Quality order inside a category is user-independent: padded per-category
        quality matrix, argsorted ONCE in __init__ (per-call rebuild was the
        flagship bottleneck, found by py-spy 2026-12-08).
        """
        cfg = self.cfg
        n = t.shape[0]
        cat_score = t - cfg.sat_beta * s  # (n, C), quality handled inside category
        best_by_cat_rank = self._best_by_rank(per_cat)
        top = np.argpartition(cat_score, -top_cats, axis=1)[:, -top_cats:]
        ncols = top_cats + q_cats
        out = np.empty((n, ncols, per_cat), dtype=np.int64)
        for j in range(top_cats):
            cj = top[:, j]
            for k in range(per_cat):
                out[:, j, k] = best_by_cat_rank[cj, k]
        if q_cats > 0:
            topq = np.argpartition(self._cat_max_q, -q_cats)[-q_cats:]
            for j in range(q_cats):
                for k in range(per_cat):
                    out[:, top_cats + j, k] = best_by_cat_rank[topq[j], k]
        return out.reshape(n, ncols * per_cat)

    def expected_reward_pool(self, t: np.ndarray, s: np.ndarray, pool: np.ndarray) -> np.ndarray:
        """E[r | s, a] for candidate pools, vectorized: pool (n, m) -> (n, m)."""
        cfg = self.cfg
        n, m = pool.shape
        c = self.cat[pool]  # (n, m)
        rows = np.repeat(np.arange(n), m)
        t_g = t[rows, c.ravel()].reshape(n, m)
        s_g = s[rows, c.ravel()].reshape(n, m)
        base = cfg.eng_a * (t_g - cfg.eng_theta0) \
            + cfg.eng_b * (self.q[pool] - 0.5) - cfg.sat_beta * s_g
        if cfg.obs_noise > 0:
            p = (_GH_W * _sigmoid(base[..., None] + cfg.obs_noise * _NOISE_GRID)).sum(axis=-1)
        else:
            p = _sigmoid(base)
        r_eng = self.q[pool] * t_g * (1.0 - cfg.sat_kappa * s_g)
        return p * r_eng

    def true_greedy(self, t: np.ndarray, s: np.ndarray, eps: float,
                    rng: np.random.Generator, pool: np.ndarray) -> np.ndarray:
        """eps-greedy on true expected immediate reward within the candidate pool."""
        n = t.shape[0]
        vals = self.expected_reward_pool(t, s, pool)
        best = pool[np.arange(n), np.argmax(vals, axis=1)]
        if eps > 0:
            mask = rng.random(n) < eps
            best[mask] = rng.integers(0, self.cfg.n_items, int(mask.sum()))
        return best

    # ---- rollouts -----------------------------------------------------------

    def rollout(self, policy, t0: np.ndarray, s0: np.ndarray,
                rng: np.random.Generator, tb0: np.ndarray | None = None,
                return_trace: bool = False):
        """Run episodes in lockstep. policy(t, s, tb, alive, step) -> items (n,).

        tb is the per-user baseline taste anchor (static); defaults to t0.
        Returns discounted returns (n,) [and optionally the trace dict].
        """
        cfg = self.cfg
        n = t0.shape[0]
        t, s = t0.copy(), s0.copy()
        tb = t0.copy() if tb0 is None else tb0
        alive = np.ones(n, dtype=bool)
        total = np.zeros(n)
        trace = {"items": [], "y": [], "r": [], "term": []} if return_trace else None
        for step in range(cfg.horizon):
            items = np.atleast_1d(
                np.asarray(policy(t, s, tb, alive, step), dtype=np.int64))
            r, term, s, t, engaged, dt = self.step(t, s, items, rng, tb)
            total += (cfg.gamma ** step) * r * alive
            if trace is not None:
                trace["items"].append(items.copy())
                trace["y"].append(engaged.copy())
                trace["r"].append(r.copy())
                trace["term"].append(term.copy())
            alive &= ~term
            if not alive.any():
                break
        if trace is not None:
            for k in trace:
                trace[k] = np.array(trace[k])
            return total, trace
        return total
