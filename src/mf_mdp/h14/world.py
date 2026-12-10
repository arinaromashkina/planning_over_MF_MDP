"""H14 world models: response / reward / hazard heads on top of the rep state.

One linear head per quantity, shared feature layout per rep:

    row(state, a) = [e_a, q_a,
                     u.e_a, û.e_a,                (mf arms; û = u/||u||)
                     counts[c(a)], t_since[c(a)], (mf_fatigue)
                     hist_K[c(a)], age_K[c(a)],   (mf_recency, aggregated window)
                     z, z * e_a]                  (gru arms)

The response/reward/hazard scores are linear in the item row, so the per-state
catalog score is ONE (d x N) matmul plus per-category gathers:

    score(a) = e_a . (w_e + w_ue*u + w_cos*û + w_zz*z)  +  q_a * w_q
             + CAT[c(a)] . w_cat  +  w_z . z  +  b

Training data is assembled by replaying logged trajectories through the rep
transitions (features of the state BEFORE each event, for the logged item).
GRU arms: the cell + linear response head are trained end-to-end on sequence
likelihood first (BPTT), then frozen; reward/hazard heads are fit on the same
layout with the frozen cell (z replayed teacher-forced).
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from mf_mdp.models.response import LogisticResponseModel
from mf_mdp.models.reward import fit_ridge, ridge_predict

from mf_mdp.h14.reps import Rep, RepState


# ------------------------------------------------------------------ feature map

class FeatureMap:
    """Layout + fast catalog scoring for one rep kind."""

    def __init__(self, rep: Rep, dim: int, q: np.ndarray):
        self.rep = rep
        self.dim = dim
        d = dim
        self.names: list[str] = []
        self.slices: dict[str, slice] = {}
        pos = 0

        def add(name, width):
            nonlocal pos
            self.names.append(name)
            self.slices[name] = slice(pos, pos + width)
            pos += width

        add("e", d)
        add("q", 1)
        if rep.use_mf:
            add("mf", 2)  # [u.e, û.e]
        if rep.use_fat or rep.use_rec:
            add("cat", 2)  # [counts/hist, t_since/age]
        if rep.use_gru:
            h = rep.gru_cell.hidden
            if h != dim:
                raise ValueError(f"zz block needs gru hidden == embed dim, got {h} vs {dim}")
            add("z", h)
            add("zz", d)  # z * e (elementwise; requires hidden == dim)
        self.size = pos
        # precomputed catalog constants
        self.q = q

    # ---- per-item rows (training assembly) --------------------------------

    def rows(self, st: RepState, items: np.ndarray, E: np.ndarray,
             cat: np.ndarray) -> np.ndarray:
        rep = self.rep
        n = len(items)
        cols = [E[items], self.q[items, None]]
        if rep.use_mf:
            u = st.mf.u
            uhat = u / max(np.linalg.norm(u), 1e-9)
            cols.append(E[items] @ np.column_stack([u, uhat]))
        if rep.use_fat:
            cols.append(np.stack([st.fat.counts[cat[items]],
                                  st.fat.t_since[cat[items]]], axis=1))
        if rep.use_rec:
            agg = rep.recency_aggregate(st.rec)
            cols.append(np.stack([agg.counts[cat[items]],
                                  agg.t_since[cat[items]]], axis=1))
        if rep.use_gru:
            z = st.gru.z
            cols.append(np.tile(z, (n, 1)))
            cols.append(E[items] * z)
        return np.concatenate(cols, axis=1)

    # ---- fast catalog scoring ---------------------------------------------

    def _cat_feats(self, st: RepState) -> np.ndarray | None:
        rep = self.rep
        if rep.use_fat:
            return np.stack([st.fat.counts, st.fat.t_since], axis=1)  # (C, 2)
        if rep.use_rec:
            agg = rep.recency_aggregate(st.rec)
            return np.stack([agg.counts, agg.t_since], axis=1)
        return None

    def catalog_scores(self, st: RepState, w: np.ndarray, b: float,
                       E: np.ndarray, cat: np.ndarray) -> np.ndarray:
        rep = self.rep
        E32 = getattr(self, "E32", None)
        Ef = E32 if E32 is not None else E
        s = Ef @ self._e_coeff(w, st).astype(Ef.dtype) + self.q * w[self.slices["q"]][0] + b
        if rep.use_gru:
            s += float(w[self.slices["z"]] @ st.gru.z)
        cf = self._cat_feats(st)
        if cf is not None:
            s += cf[cat] @ w[self.slices["cat"]]
        return s

    def _e_coeff(self, w: np.ndarray, st: RepState) -> np.ndarray:
        """Item-embedding coefficient of one head (vector over raw e)."""
        rep = self.rep
        e_coeff = w[self.slices["e"]].copy()
        if rep.use_mf:
            u = st.mf.u
            uhat = u / max(np.linalg.norm(u), 1e-9)
            sl = self.slices["mf"]
            e_coeff += w[sl][0] * u + w[sl][1] * uhat
        if rep.use_gru:
            z = st.gru.z
            e_coeff += w[self.slices["zz"]] * z
        return e_coeff


# ------------------------------------------------------------------ world model

@dataclass
class WorldModel:
    rep: Rep
    fmap: FeatureMap
    resp_w: np.ndarray
    resp_b: float
    rew_w: np.ndarray
    rew_b: float
    haz_w: np.ndarray
    haz_b: float
    E: np.ndarray
    q: np.ndarray
    cat: np.ndarray
    dt_plan: float = 1.13  # mean lognormal gap exp(sigma^2/2)
    _gpu_mm_fn: object | None = None  # optional (N,d)@(d,k) accelerator (CUDA)

    def _fast_mm(self, A32: np.ndarray, B: np.ndarray) -> np.ndarray:
        fn = self._gpu_mm_fn
        if fn is not None:
            return fn(A32, B)
        return A32 @ B

    def p_catalog(self, st: RepState) -> np.ndarray:
        z = self.fmap.catalog_scores(st, self.resp_w, self.resp_b, self.E, self.cat)
        return 1.0 / (1.0 + np.exp(-np.clip(z, -30, 30)))

    def R_catalog(self, st: RepState) -> np.ndarray:
        return self.fmap.catalog_scores(st, self.rew_w, self.rew_b, self.E, self.cat)

    def h_catalog(self, st: RepState) -> np.ndarray:
        z = self.fmap.catalog_scores(st, self.haz_w, self.haz_b, self.E, self.cat)
        return 1.0 / (1.0 + np.exp(-np.clip(z, -30, 30)))

    def triple_catalog(self, st: RepState) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """(p, R, h) over the catalog in ONE E32 pass. The per-step catalog scan
        is memory-bandwidth-bound at flagship scale (25 MB per pass), so the
        planners route all hot loops through this instead of three passes."""
        ws = (self.resp_w, self.rew_w, self.haz_w)
        e3 = np.stack([self.fmap._e_coeff(w, st) for w in ws], axis=1)
        S = self._fast_mm(self.fmap.E32, e3.astype(self.fmap.E32.dtype))  # (N, 3)
        q3 = np.array([w[self.fmap.slices["q"]][0] for w in ws])
        S += self.q[:, None] * q3[None, :]
        cf = self.fmap._cat_feats(st)
        if cf is not None:
            c3 = np.stack([w[self.fmap.slices["cat"]] for w in ws], axis=1)
            S += cf[self.cat] @ c3
        if self.rep.use_gru:
            S += np.array([float(w[self.fmap.slices["z"]] @ st.gru.z) for w in ws])[None, :]
        S += np.array([self.resp_b, self.rew_b, self.haz_b])[None, :]
        p = 1.0 / (1.0 + np.exp(-np.clip(S[:, 0], -30, 30)))
        h = 1.0 / (1.0 + np.exp(-np.clip(S[:, 2], -30, 30)))
        return p, S[:, 1], h

    def expected_reward_catalog(self, st: RepState) -> np.ndarray:
        p, R, _ = self.triple_catalog(st)
        return p * R

    def p_items(self, st: RepState, items: np.ndarray) -> np.ndarray:
        X = self.fmap.rows(st, items, self.E, self.cat)
        z = X @ self.resp_w + self.resp_b
        return 1.0 / (1.0 + np.exp(-np.clip(z, -30, 30)))

    def R_items(self, st: RepState, items: np.ndarray) -> np.ndarray:
        X = self.fmap.rows(st, items, self.E, self.cat)
        return X @ self.rew_w + self.rew_b

    def h_items(self, st: RepState, items: np.ndarray) -> np.ndarray:
        X = self.fmap.rows(st, items, self.E, self.cat)
        z = X @ self.haz_w + self.haz_b
        return 1.0 / (1.0 + np.exp(-np.clip(z, -30, 30)))

    def transition(self, st: RepState, item: int, engaged: bool) -> RepState:
        return self.rep.transition(st, item, int(self.cat[item]), engaged,
                                   self.dt_plan, self.E)


# ------------------------------------------------------------------ training

def assemble_features(rep: Rep, trajs: dict, E: np.ndarray, cat: np.ndarray,
                      ials_A0: np.ndarray, gru_cell=None) -> tuple[np.ndarray, ...]:
    """Replay trajectories; return per-event (X, y, r, term, dt, user) rows.

    trajs: dict with per-user arrays items/cats/y/dt/r/term and lengths (see runner).
    """
    fmap = FeatureMap(rep, E.shape[1], q=np.zeros(E.shape[0]))  # q filled by caller rows
    fmap.q = trajs["q"]
    X_rows, y_rows, r_rows, term_rows, dt_rows, usr_rows = [], [], [], [], [], []
    lengths, users = trajs["lengths"], trajs["users"]
    pos = 0
    for u_idx, length in enumerate(lengths):
        sl = slice(pos, pos + length)
        pos += length
        items = trajs["items"][sl]
        cats = trajs["cats"][sl]
        y = trajs["y"][sl]
        dt = trajs["dt"][sl]
        r = trajs["r"][sl]
        term = trajs["term"][sl]
        st = rep.init_state(items[:0], cats[:0], y[:0], dt[:0], E, ials_A0)
        for t in range(length):
            X_rows.append(fmap.rows(st, items[t : t + 1], E, cat)[0])
            y_rows.append(y[t])
            r_rows.append(r[t])
            term_rows.append(term[t])
            dt_rows.append(dt[t])
            usr_rows.append(u_idx)
            st = rep.transition(st, int(items[t]), int(cats[t]), bool(y[t]),
                                float(dt[t]), E)
    return (np.vstack(X_rows), np.asarray(y_rows, float), np.asarray(r_rows, float),
            np.asarray(term_rows, float), np.asarray(dt_rows, float),
            np.asarray(usr_rows))


def _fit_logistic_standardized(X: np.ndarray, y: np.ndarray, l2: float,
                               lr: float, n_steps: int) -> tuple[np.ndarray, float]:
    """Logistic on standardized features; weights returned in RAW feature space.

    Fitting lr=0.5 logistic on unstandardized features gave ECE ~0.43 in the
    pilot; the affine standardization is folded back into raw-space weights so
    the fast catalog scorer (one matmul over raw features) is unchanged.
    """
    mu = X.mean(axis=0)
    sd = X.std(axis=0)
    sd = np.where(sd < 1e-9, 1.0, sd)
    Xs = (X - mu) / sd
    m = LogisticResponseModel(l2=l2, lr=lr, n_steps=n_steps)
    m.fit(Xs, y)
    w_raw = m.weights / sd
    b_raw = float(m.bias - np.sum(m.weights * mu / sd))
    return w_raw, b_raw


def fit_structured_heads(rep: Rep, X: np.ndarray, y: np.ndarray, r: np.ndarray,
                         term: np.ndarray, ridge_lam: float = 1.0,
                         hazard_l2: float = 1e-3) -> dict:
    """Response (logistic) + reward (ridge on engages) + hazard (logistic)."""
    resp_w, resp_b = _fit_logistic_standardized(X, y, 1e-3, 0.5, 500)
    engaged = y == 1
    rew_full = fit_ridge(X[engaged], r[engaged], ridge_lam)  # last coord = intercept
    haz_w, haz_b = _fit_logistic_standardized(X, term, hazard_l2, 0.5, 300)
    return {"resp_w": resp_w, "resp_b": resp_b,
            "rew_w": rew_full[:-1], "rew_b": float(rew_full[-1]),
            "haz_w": haz_w, "haz_b": haz_b}


def attach_heads(rep: Rep, E: np.ndarray, q: np.ndarray, cat: np.ndarray,
                 heads: dict, dt_plan: float) -> WorldModel:
    fmap = FeatureMap(rep, E.shape[1], q)
    fmap.E32 = E.astype(np.float32)
    return WorldModel(rep=rep, fmap=fmap, E=E, q=q, cat=cat, dt_plan=dt_plan, **heads)


# ------------------------------------------------------------------ GRU (torch)

class GRUCellWrapper:
    """torch GRUCell + linear response head; numpy in/out. Import-guarded."""

    def __init__(self, dim: int, hidden: int = 32, seed: int = 0):
        if hidden != dim:
            raise ValueError(f"zz interaction block needs hidden == dim, got {hidden} vs {dim}")
        try:
            import torch
        except ImportError as e:  # pragma: no cover
            raise ImportError("gru reps need torch (pip install torch)") from e
        self.dim, self.hidden = dim, hidden
        g = torch.Generator().manual_seed(seed)
        self.cell = torch.nn.GRUCell(dim + 2, hidden)
        self.head_w = torch.nn.Parameter(torch.zeros(hidden + dim + 1))
        self.head_b = torch.nn.Parameter(torch.zeros(1))
        with torch.no_grad():
            for p in self.cell.parameters():
                p.copy_(torch.randn(p.shape, generator=g) * 0.1)
        self._seed = seed

    @staticmethod
    def _torch():
        import torch
        return torch

    def zero_state(self) -> np.ndarray:
        return np.zeros(self.hidden)

    def _x(self, e_item: np.ndarray, y: float, dt: float) -> np.ndarray:
        return np.concatenate([e_item, [float(y), np.log1p(dt)]])

    def step(self, z: np.ndarray, e_item: np.ndarray, y: float, dt: float) -> np.ndarray:
        torch = self._torch()
        with torch.no_grad():
            x = torch.tensor(self._x(e_item, y, dt), dtype=torch.float32)[None, :]
            h = torch.tensor(z, dtype=torch.float32)[None, :]
            h2 = self.cell(x, h)
        return h2.numpy()[0]

    def fit(self, trajs: dict, epochs: int = 10, lr: float = 2e-2,
            control: str = "clean", batch_users: int = 128, seed: int = 0,
            log_every: int = 0):
        """End-to-end BPTT: predict y_t from (z_t, e_{a_t}, q_{a_t}).

        control (H2 negative controls): clean | shuffle | no_response | random_action
        corrupts the ENCODER inputs only; the response head always scores the true
        (z_t, a_t).
        """
        torch = self._torch()
        rng = np.random.default_rng(seed)
        E_all = trajs["E"]
        q_all = trajs["q"]
        lengths = trajs["lengths"]
        users = np.arange(len(lengths))
        opt = torch.optim.Adam([
            {"params": self.cell.parameters()},
            {"params": [self.head_w, self.head_b]},
        ], lr=lr)
        lossf = torch.nn.BCEWithLogitsLoss(reduction="none")
        H = int(lengths.max())
        total_loss, n_loss = 0.0, 0
        for ep in range(epochs):
            perm = rng.permutation(users)
            for b0 in range(0, len(perm), batch_users):
                batch = perm[b0 : b0 + batch_users]
                Ls = lengths[batch]
                B, Lm = len(batch), int(Ls.max())
                items = np.full((B, Lm), -1, dtype=np.int64)
                ys = np.zeros((B, Lm))
                dts = np.zeros((B, Lm))
                for i, u in enumerate(batch):
                    sl = slice(int(trajs["offsets"][u]), int(trajs["offsets"][u] + Ls[i]))
                    items[i, : Ls[i]] = trajs["items"][sl]
                    ys[i, : Ls[i]] = trajs["y"][sl]
                    dts[i, : Ls[i]] = trajs["dt"][sl]
                enc_items = items.copy()
                enc_ys = ys.copy()
                if control == "shuffle":
                    for i in range(B):
                        enc_items[i, : Ls[i]] = items[i, rng.permutation(Ls[i])]
                elif control == "no_response":
                    enc_ys[:, :] = 0.0
                elif control == "random_action":
                    enc_items = rng.integers(0, E_all.shape[0], items.shape)
                mask = np.arange(Lm)[None, :] < Ls[:, None]
                # encoder inputs: x_t = [e_{a_{t-1}}, y_{t-1}, log1p dt_t]
                prev_items = np.roll(enc_items, 1, axis=1)
                prev_y = np.roll(enc_ys, 1, axis=1)
                prev_items[:, 0] = -1  # start token -> zeros
                prev_y[:, 0] = 0.0
                x = np.zeros((B, Lm, self.dim + 2), dtype=np.float32)
                valid_prev = prev_items >= 0
                x[valid_prev, : self.dim] = E_all[prev_items[valid_prev]]
                x[..., self.dim] = prev_y * valid_prev
                x[..., self.dim + 1] = np.log1p(dts)
                xt = torch.tensor(x)
                h = torch.zeros(B, self.hidden)
                hs = []
                for t in range(Lm):
                    h = self.cell(xt[:, t], h)
                    hs.append(h)
                Hs = torch.stack(hs, dim=1)  # (B, Lm, hidden)
                e_cur = torch.zeros(B, Lm, self.dim)
                e_cur[mask] = torch.tensor(E_all[items[mask]], dtype=torch.float32)
                q_cur = torch.tensor(q_all[items.clip(min=0)], dtype=torch.float32)
                feat = torch.cat([Hs, e_cur, q_cur[..., None]], dim=-1)
                logits = feat @ self.head_w + self.head_b
                loss = (lossf(logits, torch.tensor(ys)) * torch.tensor(mask, dtype=torch.float32)).sum()
                n = float(mask.sum())
                opt.zero_grad()
                (loss / n).backward()
                opt.step()
                total_loss, n_loss = total_loss + float(loss), n_loss + n
            if log_every and (ep % log_every == 0):
                print(f"  gru epoch {ep}: mean BCE {total_loss / max(n_loss, 1):.4f}")
                total_loss, n_loss = 0.0, 0
        return self

    def head_weights(self) -> tuple[np.ndarray, float]:
        w = self.head_w.detach().numpy()
        return w, float(self.head_b.detach().numpy().item())
