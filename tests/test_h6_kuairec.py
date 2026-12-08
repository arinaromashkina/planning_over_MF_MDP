"""H6 E5 invariants: KuaiRec loader + decision/ranking replay engine.

Covers (protocol docs/H6_KUAIREC_PROTOCOL.md sec. 6):
- label rule: y=1 iff watch_ratio >= tau_pos; y=0 iff < tau_neg; middle band = -1;
- ArmState fast path == DynamicUserTracker (online AND batch), all kinds, decay 0/>0;
- ambiguous band: consumed but never a channel update, earns reward 0;
- decision replay reveals only shown items (no leakage) and is deterministic;
- hindsight oracle >= every arm on synthetic data;
- ranking replay: consumed items excluded, ranks 1-based;
- end-to-end run_seed on synthetic users is reproducible;
- real big_matrix.csv (skipped when absent): schema, density, duplicates, ranges.
"""

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "experiments" / "h6"))

import run_kuairec_foldin as e5
from mf_mdp.data.kuairec import TAU_NEG, TAU_POS, KuaiRecMatrix, load_small_matrix
from mf_mdp.dynamic import DynamicFoldInConfig, DynamicUserTracker, Event
from mf_mdp.mf import IALSConfig

D = 16
N_ITEMS = 40
IALS = IALSConfig(dim=D, alpha=10.0, lam=0.1, n_iter=3)


def make_V(seed=0, n=N_ITEMS):
    rng = np.random.default_rng(seed)
    V = rng.normal(0, 1, (n, D))
    return V / np.linalg.norm(V, axis=1, keepdims=True)


def A_base_of(V):
    return IALS.lam * np.eye(D) + V.T @ V


def stream(seed=1, n=30, t_max=20.0):
    """Sorted random labeled event stream (t_day, item, y)."""
    rng = np.random.default_rng(seed)
    ts = np.sort(rng.uniform(0, t_max, n))
    items = rng.integers(0, N_ITEMS, n)
    ys = rng.integers(0, 2, n)
    return ts, items, ys


# --------------------------------------------------------------------------- labels
def test_labels_thresholds():
    m = KuaiRecMatrix(
        user_idx=np.zeros(5, dtype=np.int64), video_idx=np.arange(5, dtype=np.int64),
        watch_ratio=np.array([0.0, 0.49, 0.5, 0.99, 1.0]), time_s=np.arange(5),
        play_duration=np.zeros(5, dtype=np.int64), video_duration=np.ones(5, dtype=np.int64),
        n_users=1, n_videos=5)
    y = m.labels()
    assert y.tolist() == [0, 0, -1, -1, 1]
    assert TAU_POS == 1.0 and TAU_NEG == 0.5


# --------------------------------------------------------------------------- equivalence
@pytest.mark.parametrize("kind", ["U0", "U1", "U2", "U3"])
@pytest.mark.parametrize("decay", [0.0, 0.3])
def test_armstate_matches_tracker_online(kind, decay):
    V = make_V()
    A_base = A_base_of(V)
    ts, items, ys = stream()
    tr = DynamicUserTracker(V, IALS, DynamicFoldInConfig(kind=kind, decay=decay,
                                                         alpha_minus=1.7))
    st = e5.ArmState(V, IALS, A_base, kind, decay, alpha_minus=1.7)
    for t, it, y in zip(ts, items, ys):
        tr.observe(Event(t=float(t), item=int(it), y=int(y)))
        st.observe(float(t), int(it), int(y))
        ref = tr.online_state(float(t))
        assert np.allclose(st.u(), ref.u, rtol=1e-10, atol=1e-12)
        _, _, P = st.matrices()
        assert np.allclose(P, ref.P, rtol=1e-10, atol=1e-12)


@pytest.mark.parametrize("kind", ["U0", "U1", "U2", "U3"])
@pytest.mark.parametrize("decay", [0.0, 0.3])
def test_armstate_init_batch_matches_tracker_batch(kind, decay):
    V = make_V()
    A_base = A_base_of(V)
    ts, items, ys = stream()
    tr = DynamicUserTracker(V, IALS, DynamicFoldInConfig(kind=kind, decay=decay))
    for t, it, y in zip(ts, items, ys):
        tr.observe(Event(t=float(t), item=int(it), y=int(y)))
    t_query = float(ts[-1] + 1.5)
    ref = tr.state(t_query)
    st = e5.ArmState(V, IALS, A_base, kind, decay)
    st.init_batch(t_query, items, ys, ts)
    assert np.allclose(st.u(), ref.u, rtol=1e-10, atol=1e-12)
    _, _, P = st.matrices()
    assert np.allclose(P, ref.P, rtol=1e-10, atol=1e-12)


def test_armstate_age_to_matches_tracker_query_time():
    V = make_V()
    A_base = A_base_of(V)
    ts, items, ys = stream()
    tr = DynamicUserTracker(V, IALS, DynamicFoldInConfig(kind="U1", decay=0.3))
    st = e5.ArmState(V, IALS, A_base, "U1", 0.3)
    for t, it, y in zip(ts, items, ys):
        tr.observe(Event(t=float(t), item=int(it), y=int(y)))
        st.observe(float(t), int(it), int(y))
    for t_q in (ts[-1], ts[-1] + 0.7, ts[-1] + 3.0):
        st.age_to(float(t_q))
        assert np.allclose(st.u(), tr.online_state(float(t_q)).u, rtol=1e-10, atol=1e-12)


# --------------------------------------------------------------------------- replay rules
def basis_setup():
    """V with duplicated directions so scores are controllable: items 1 and 2 share the
    e_0 direction (user likes e_0), item 3 is e_1."""
    V = np.zeros((N_ITEMS, D))
    V[0] = np.eye(D)[0]
    V[1] = np.eye(D)[0]
    V[2] = np.eye(D)[0]
    V[3] = np.eye(D)[1]
    rng = np.random.default_rng(0)
    V[4:] = rng.normal(0, 1, (N_ITEMS - 4, D))
    V /= np.linalg.norm(V, axis=1, keepdims=True)
    return V


def test_ambiguous_band_consumed_not_negative():
    V = basis_setup()
    st = e5.ArmState(V, IALS, A_base_of(V), "U3", 0.0, alpha_minus=1.0)
    st.init_batch(0.0, np.array([0]), np.array([1]), np.array([0.0]))  # likes e_0
    consumed = np.zeros(N_ITEMS, dtype=bool)
    consumed[0] = True
    # item 1 (e_0 direction, top score) is AMBIGUOUS (y=-1); item 2 positive; item 3 negative
    cand = np.array([1, 2, 3])
    cand_t = np.array([1.0, 1.0, 1.0])
    cand_y = np.array([-1, 1, 0])
    cand_wr = np.array([0.7, 1.3, 0.1])
    j, wr, chosen = e5.decision_replay(st, V, np.linalg.norm(V, axis=1), consumed,
                                       cand, cand_t, cand_y, cand_wr, H=3)
    assert chosen[0] == 1  # ambiguous item shown first (top cosine)
    assert j == pytest.approx((0.0 + 1.0 + 0.0) / 3)  # ambiguous earns 0
    # negative channel received ONLY item 3; ambiguous item 1 left no trace
    B_m, _ = st.ch["-"]
    v3 = V[3]
    assert np.allclose(B_m, IALS.alpha * np.outer(v3, v3), atol=1e-12)
    B_p, _ = st.ch["+"]
    v0, v2 = V[0], V[2]  # init positive (item 0) + shown positive (item 2)
    assert np.allclose(B_p, IALS.alpha * (np.outer(v0, v0) + np.outer(v2, v2)), atol=1e-12)


def test_decision_replay_reveals_only_shown_items():
    V = basis_setup()
    st = e5.ArmState(V, IALS, A_base_of(V), "U3", 0.0)
    st.init_batch(0.0, np.array([0]), np.array([1]), np.array([0.0]))
    consumed = np.zeros(N_ITEMS, dtype=bool)
    consumed[0] = True
    cand = np.array([1, 2])  # item 1 top-scored, item 2 never shown at H=1
    st2 = e5.ArmState(V, IALS, A_base_of(V), "U3", 0.0)
    st2.init_batch(0.0, np.array([0]), np.array([1]), np.array([0.0]))
    e5.decision_replay(st, V, np.linalg.norm(V, axis=1), consumed,
                       cand, np.array([1.0, 1.0]), np.array([1, 1]),
                       np.array([1.2, 1.2]), H=1)
    e5.decision_replay(st2, V, np.linalg.norm(V, axis=1), consumed,
                       np.array([1]), np.array([1.0]), np.array([1]), np.array([1.2]), H=1)
    assert np.allclose(st.ch["+"][0], st2.ch["+"][0], atol=1e-12)
    assert np.allclose(st.u(), st2.u(), atol=1e-12)


def test_decision_replay_deterministic():
    V = basis_setup()
    consumed = np.zeros(N_ITEMS, dtype=bool)
    consumed[0] = True
    cand = np.arange(1, 10)
    kw = dict(cand_t=np.linspace(1, 2, 9), cand_y=np.array([1, 0, -1, 1, 0, 1, -1, 0, 1]),
              cand_wr=np.full(9, 1.1), H=5)
    outs = []
    for _ in range(2):
        st = e5.ArmState(V, IALS, A_base_of(V), "U4", 0.2, alpha_minus=2.0)
        st.init_batch(0.0, np.array([0]), np.array([1]), np.array([0.0]))
        outs.append(e5.decision_replay(st, V, np.linalg.norm(V, axis=1), consumed,
                                       cand, kw["cand_t"], kw["cand_y"], kw["cand_wr"],
                                       kw["H"]))
    assert outs[0][0] == outs[1][0] and outs[0][2] == outs[1][2]


def test_oracle_bounds_arms():
    rng = np.random.default_rng(3)
    V = make_V(seed=3)
    consumed = np.zeros(N_ITEMS, dtype=bool)
    consumed[:5] = True
    cand = np.arange(5, N_ITEMS)
    cand_t = np.sort(rng.uniform(1, 2, len(cand)))
    cand_y = rng.integers(-1, 2, len(cand))
    cand_wr = rng.uniform(0, 2, len(cand))
    obs = cand_y[cand_y >= 0]
    oracle = float(np.mean(np.sort(obs)[-5:]))
    for kind, dec, am in [("U0", 0.0, 1.0), ("U1", 0.2, 1.0), ("U2", 0.2, 1.0),
                          ("U3", 0.2, 1.0), ("U3", 0.1, 2.0)]:
        st = e5.ArmState(V, IALS, A_base_of(V), kind, dec, alpha_minus=am)
        st.init_batch(0.0, rng.integers(0, 5, 3), np.array([1, 0, 1]),
                      np.array([0.0, 0.5, 1.0]))
        j, _, _ = e5.decision_replay(st, V, np.linalg.norm(V, axis=1), consumed,
                                     cand, cand_t, cand_y, cand_wr, H=5)
        assert j <= oracle + 1e-12


def test_ranking_replay_excludes_consumed():
    V = basis_setup()
    st = e5.ArmState(V, IALS, A_base_of(V), "U0", 0.0)
    st.init_batch(0.0, np.array([0]), np.array([1]), np.array([0.0]))  # u ~ e_0
    consumed = np.zeros(N_ITEMS, dtype=bool)
    consumed[0] = True
    # next positive is item 1 (e_0 direction): item 0 would outrank it but is consumed
    ranks = e5.ranking_replay(st, V, np.linalg.norm(V, axis=1), consumed,
                              np.array([1.0]), np.array([1]), np.array([1]))
    assert ranks == [1]
    # after the event, item 1 is consumed too: a repeated positive on item 1 ranks by
    # the remaining e_0-direction item (item 2) being unconsumed... item 1 itself excluded
    ranks2 = e5.ranking_replay(st, V, np.linalg.norm(V, axis=1), consumed,
                               np.array([2.0]), np.array([2]), np.array([1]))
    assert ranks2 == [1]  # item 2 is the top unconsumed e_0-direction item


def test_frozen_clock_disables_within_episode_aging():
    V = basis_setup()
    consumed = np.zeros(N_ITEMS, dtype=bool)
    consumed[0] = True
    cand = np.arange(1, 8)
    cand_y = np.array([1, 0, 1, 0, 1, 0, 1])
    cand_wr = np.full(7, 1.2)
    t_spread = np.array([1.0, 5.0, 9.0, 13.0, 17.0, 21.0, 25.0])
    t_flat = np.full(7, 1.0)

    def run(ts, frozen):
        st = e5.ArmState(V, IALS, A_base_of(V), "U1", 0.3)
        st.init_batch(0.0, np.array([0]), np.array([1]), np.array([0.0]))
        out = e5.decision_replay(st, V, np.linalg.norm(V, axis=1), consumed,
                                 cand, ts, cand_y, cand_wr, H=5, frozen_clock=frozen)
        return out, st

    (j_sf, _, chosen_sf), st_sf = run(t_spread, True)
    (j_ff, _, chosen_ff), st_ff = run(t_flat, True)
    (j_s, _, _), st_s = run(t_spread, False)
    assert chosen_sf == chosen_ff and j_sf == j_ff  # frozen: timestamps irrelevant
    # unfrozen aging strictly shrinks the accumulated channel statistics
    assert np.linalg.norm(st_s.ch["main"][0]) < np.linalg.norm(st_sf.ch["main"][0])


def test_mf_state_uses_composed_u_for_dual_channel():
    """The diagnostic MFState must expose the arm's actual user vector (u_eff for U3/U4),
    not the positive-channel solve (regression: E4 used the tracker state u)."""
    V = make_V()
    ts, items, ys = stream()
    st = e5.ArmState(V, IALS, A_base_of(V), "U3", 0.2, alpha_minus=1.7)
    for t, it, y in zip(ts, items, ys):
        st.observe(float(t), int(it), int(y))
    mf = e5._mf_state(st, 5)
    assert np.allclose(mf.u, st.u(), atol=1e-12)
    assert len(mf.consumed) == 5
    _, _, P = st.matrices()
    assert np.allclose(mf.P, P, atol=1e-12)


# --------------------------------------------------------------------------- integration
def synthetic_users(n_users=12, n_items=N_ITEMS, seed=0):
    rng = np.random.default_rng(seed)
    users = []
    for _ in range(n_users):
        n = rng.integers(60, 120)
        t = np.sort(rng.uniform(0, 14, n))
        it = rng.integers(0, n_items, n)
        wr = rng.uniform(0, 2.2, n)
        y = np.full(n, -1, dtype=np.int8)
        y[wr >= 1.0] = 1
        y[wr < 0.5] = 0
        users.append((t, it, y, wr))
    return users


def test_run_seed_synthetic_reproducible():
    users = synthetic_users()
    out1 = e5.run_seed(0, users, n_users=len(users), n_items=N_ITEMS)
    out2 = e5.run_seed(0, users, n_users=len(users), n_items=N_ITEMS)
    for arm in ("U0", "U4", "Static", "Plan1_U4"):
        assert np.array_equal(np.asarray(out1["decision"][arm]["J"], dtype=float),
                              np.asarray(out2["decision"][arm]["J"], dtype=float),
                              equal_nan=True)
    assert out1["u4_selection"] == out2["u4_selection"]
    assert set(out1["decision"]) >= {"U0", "U1", "U2", "U3", "U4", "Static",
                                     "Plan1_U0", "Plan1_U4"}
    for arm in ("U0", "U1", "U2", "U3", "U4"):
        assert len(out1["decision"][arm]["J"]) == len(users)
        assert len(out1["ranking"][arm]["r10"]) == len(users)
    sel = out1["u4_selection"]
    assert (sel["decay"], sel["alpha_minus"]) in [(d, a) for d, a in e5.U4_GRID]
    summary = e5.summarize([out1])
    assert e5.verdict(summary) in ("SUPPORTED", "REJECTED", "SPLIT", "INCONCLUSIVE")


# --------------------------------------------------------------------------- real data
def _find_data():
    root = Path(__file__).resolve().parent.parent / "data" / "KuaiRec"
    for cand in (root, root / "data", root / "KuaiRec", root / "KuaiRec" / "data"):
        if (cand / "small_matrix.csv").exists():
            return cand / "small_matrix.csv"
    return root / "small_matrix.csv"


DATA = _find_data()


@pytest.mark.skipif(not DATA.exists(), reason="KuaiRec small_matrix.csv not downloaded")
def test_real_small_matrix_schema():
    m = load_small_matrix(DATA)
    assert m.n_users == 1411 and m.n_videos == 3327
    assert len(m.user_idx) > 4_000_000
    assert m.n_skipped > 0  # rows with missing response are dropped and counted
    density = len(m.user_idx) / (m.n_users * m.n_videos)
    assert density > 0.95  # fully-observed claim (valid-response pairs)
    key = m.user_idx * m.n_videos + m.video_idx
    assert len(np.unique(key)) == len(key)  # exactly one row per pair (audit 2026-12-05)
    # 0.0 = instant skip (29k rows); heavy re-watch loops reach ~570 (99 rows > 100)
    assert m.watch_ratio.min() >= 0 and np.quantile(m.watch_ratio, 0.999) < 20
    assert m.time_s.min() > 1_500_000_000  # after 2017
    y = m.labels()
    assert 0.0 < (y == 1).mean() < 1.0 and 0.0 < (y == 0).mean() < 1.0
