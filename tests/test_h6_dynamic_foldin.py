"""H6 invariants: dynamic fold-in update rules (design doc sec. 9 test list).

Covered:
- an unexposed item never updates the state as a negative;
- a confirmed y=0 updates the state only with known exposure (U2/U3);
- recency decay monotonically down-weights old events;
- zero decay reproduces the baseline (U1 == U0 == mf.user_state; U2 with neg_extra=0 == U1);
- U3 positive/negative channels live in the shared item-factor space;
- evaluation responses do not enter the state before their observation time;
- online and batch updates agree step by step;
- fixed seeds / construction are reproducible.
"""

import numpy as np
import pytest

from mf_mdp.dynamic import DynamicFoldInConfig, DynamicUserTracker, Event
from mf_mdp.mdp import similarity
from mf_mdp.mf import IALSConfig, user_state

D = 16
N_ITEMS = 30
IALS = IALSConfig(dim=D, alpha=10.0, lam=0.1, n_iter=3)


def make_V(seed=0):
    rng = np.random.default_rng(seed)
    V = rng.normal(0, 1, (N_ITEMS, D))
    return V / np.linalg.norm(V, axis=1, keepdims=True)


def make_tracker(kind="U0", seed=0, **kw):
    return DynamicUserTracker(make_V(seed), IALS, DynamicFoldInConfig(kind=kind, **kw))


def stream(seed=1, n=8, t_max=20, p_neg=0.4, p_unexposed=0.2):
    """Random exposed-dominant event stream (non-decreasing integer times)."""
    rng = np.random.default_rng(seed)
    ts = np.sort(rng.integers(0, t_max, n))
    events = []
    for t in ts:
        y = 1 if rng.random() > p_neg else 0
        events.append(Event(int(t), int(rng.integers(0, N_ITEMS)), int(y), exposed=True))
    for t in ts[:2]:
        events.append(Event(int(t), int(rng.integers(0, N_ITEMS)), 0, exposed=False))
    events.sort(key=lambda e: e.t)
    return events


# --------------------------------------------------------------------- baseline

def test_u0_equals_user_state():
    """U0 with decay=0 must coincide with the paper fold-in mf.user_state."""
    tr = make_tracker("U0")
    events = stream()
    items = []
    for e in events:
        tr.observe(e)
        if e.exposed and e.y == 1:
            items.append(e.item)
    st = tr.state()
    ref = user_state(tr.V, np.asarray(items, dtype=np.int64), IALS)
    np.testing.assert_allclose(st.P, ref.P, atol=1e-10)
    np.testing.assert_allclose(st.u, ref.u, atol=1e-10)
    # consumed tracks every exposure (positives and confirmed skips), sorted unique
    assert st.consumed == tuple(sorted({e.item for e in events if e.exposed}))


def test_zero_decay_u1_equals_u0_and_u2_neutral_equals_u1():
    ev = stream()
    tr_u0, tr_u1, tr_u2 = make_tracker("U0"), make_tracker("U1"), make_tracker("U2", neg_extra=0.0)
    for e in ev:
        tr_u0.observe(e)
        tr_u1.observe(e)
        tr_u2.observe(e)
    s0, s1, s2 = tr_u0.state(), tr_u1.state(), tr_u2.state()
    np.testing.assert_allclose(s0.P, s1.P, atol=1e-12)
    np.testing.assert_allclose(s0.u, s1.u, atol=1e-12)
    np.testing.assert_allclose(s1.P, s2.P, atol=1e-12)
    np.testing.assert_allclose(s1.u, s2.u, atol=1e-12)


# -------------------------------------------------------------- exposure gating

@pytest.mark.parametrize("kind", ["U0", "U1", "U2", "U3"])
def test_unexposed_event_is_neutral(kind):
    tr = make_tracker(kind, decay=0.1)
    for e in stream(seed=3)[:6]:
        tr.observe(e)
    t_ref = tr.events[-1].t
    before = tr.state(t_ref)
    tr.observe(Event(t=t_ref, item=7, y=0, exposed=False))
    after = tr.state(t_ref)  # same time index: decay weights must not move either
    np.testing.assert_allclose(before.P, after.P, atol=0.0, rtol=0.0)
    np.testing.assert_allclose(before.u, after.u, atol=0.0, rtol=0.0)
    assert 7 not in after.consumed


def test_confirmed_negative_updates_only_with_exposure():
    """U2: an exposed y=0 adds precision along v (skip = evidence of non-interest);
    the same y=0 without exposure changes nothing."""
    tr = make_tracker("U2", decay=0.0)
    for e in stream(seed=4, p_neg=0.0):  # positives only so far
        tr.observe(e)
    before = tr.state()
    tr.observe(Event(t=30, item=5, y=0, exposed=False))  # NOT shown: must be ignored
    np.testing.assert_allclose(before.P, tr.state().P, atol=1e-12)
    tr.observe(Event(t=31, item=5, y=0, exposed=True))  # shown, no response
    after = tr.state()
    assert not np.allclose(before.P, after.P), "exposed skip must move the precision"
    v = tr.V[5]
    assert float(v @ (after.P @ v)) < float(v @ (before.P @ v)), "precision along v must shrink"


# ----------------------------------------------------------------- recency decay

def test_decay_downweights_old_events():
    """Two positives: old on item A, recent on item B. Decay must rotate u toward B."""
    rng = np.random.default_rng(7)
    V = make_V(7)
    # well-separated items
    A, B = 0, 1
    V[A] = rng.normal(0, 1, D); V[A] /= np.linalg.norm(V[A])
    V[B] = rng.normal(0, 1, D); V[B] /= np.linalg.norm(V[B])
    assert abs(float(V[A] @ V[B])) < 0.5

    def u_of(decay):
        tr = DynamicUserTracker(V, IALS, DynamicFoldInConfig(kind="U1", decay=decay))
        tr.observe(Event(t=0, item=A, y=1))
        tr.observe(Event(t=10, item=B, y=1))
        return tr.state(t=10).u

    cosA = lambda u: float(similarity(u, V[A], "cos"))
    cosB = lambda u: float(similarity(u, V[B], "cos"))
    assert cosB(u_of(1.0)) > cosB(u_of(0.1)) > cosB(u_of(0.0))
    assert cosA(u_of(1.0)) < cosA(u_of(0.0))


# ------------------------------------------------------------------ U3 channels

def test_u3_channels_share_item_space_and_combine():
    """u_eff = normalize(alpha_plus*u+ - alpha_minus*u-); with positives only and
    alpha_plus=1 the state is the normalized positive-only fold-in."""
    ev = stream(seed=5, p_neg=0.0)
    tr3 = make_tracker("U3", decay=0.2, alpha_plus=1.0, alpha_minus=1.0)
    tr1 = make_tracker("U1", decay=0.2)
    for e in ev:
        tr3.observe(e)
        tr1.observe(e)
    s3, s1 = tr3.state(), tr1.state()
    assert s3.u.shape == (D,)  # both channels live in the same R^d item-factor space
    np.testing.assert_allclose(s3.u, s1.u / np.linalg.norm(s1.u), atol=1e-10)
    assert abs(np.linalg.norm(s3.u) - 1.0) < 1e-10


def test_u3_negative_channel_pushes_away():
    """A confirmed run of skips on item C must reduce cos(u_eff, v_C) vs positives-only."""
    rng = np.random.default_rng(11)
    V = make_V(11)
    C = 2
    tr_pos = make_tracker("U1", seed=11, decay=0.0)
    tr_dual = make_tracker("U3", seed=11, decay=0.0, alpha_plus=1.0, alpha_minus=1.0)
    for t in range(6):
        e = Event(t=t, item=(t % N_ITEMS if t % 2 == 0 else 9), y=1)
        tr_pos.observe(e)
        tr_dual.observe(e)
    before = similarity(tr_pos.state().u, V[C], "cos")
    for t in range(6, 12):
        tr_pos.observe(Event(t=t, item=C, y=0, exposed=True))   # U1 ignores skips
        tr_dual.observe(Event(t=t, item=C, y=0, exposed=True))  # U3 folds them in
    after_pos = similarity(tr_pos.state().u, V[C], "cos")
    after_dual = similarity(tr_dual.state().u, V[C], "cos")
    assert after_pos == pytest.approx(before, abs=1e-12)
    assert after_dual < before


# ------------------------------------------------------- time isolation (no leak)

def test_state_excludes_future_events():
    ev = stream(seed=9)
    full = make_tracker("U2", decay=0.05)
    for e in ev:
        full.observe(e)
    t_cut = ev[len(ev) // 2].t
    partial = make_tracker("U2", decay=0.05)
    for e in ev:
        if e.t <= t_cut:
            partial.observe(e)
    np.testing.assert_allclose(full.state(t=t_cut).P, partial.state().P, atol=1e-10)
    np.testing.assert_allclose(full.state(t=t_cut).u, partial.state().u, atol=1e-10)
    assert full.state(t=t_cut).consumed == partial.state().consumed


def test_observe_requires_non_decreasing_time():
    tr = make_tracker("U0")
    tr.observe(Event(t=3, item=1, y=1))
    with pytest.raises(ValueError):
        tr.observe(Event(t=2, item=2, y=1))


# ------------------------------------------------------- online vs batch agreement

@pytest.mark.parametrize("kind", ["U0", "U1", "U2", "U3"])
def test_online_batch_consistency(kind):
    tr = make_tracker(kind, seed=13, decay=0.15,
                      **({"neg_extra": 5.0} if kind == "U2" else {}))
    for e in stream(seed=13):
        tr.observe(e)
        t = e.t
        so, sb = tr.online_state(t), tr.state(t)
        np.testing.assert_allclose(so.P, sb.P, rtol=1e-10, atol=1e-12)
        np.testing.assert_allclose(so.u, sb.u, rtol=1e-10, atol=1e-12)


# ------------------------------------------------------------------ determinism

def test_reproducibility():
    def build():
        tr = make_tracker("U3", seed=17, decay=0.1, alpha_plus=0.7, alpha_minus=1.3)
        for e in stream(seed=17):
            tr.observe(Event(e.t, e.item, e.y, e.exposed))
        return tr.state()
    s1, s2 = build(), build()
    np.testing.assert_array_equal(s1.P, s2.P)
    np.testing.assert_array_equal(s1.u, s2.u)
    assert s1.consumed == s2.consumed
