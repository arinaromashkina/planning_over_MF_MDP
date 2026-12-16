import numpy as np
import pytest
from mf_mdp.study.ials import Confidence, FactorSpace, Pair, train_count_ials
from mf_mdp.study.metrics import ranking_metrics, stable_rank
from mf_mdp.study.data import Events, split_events


def direct(V, lam, pairs, background=1.):
    c = np.full(len(V), background)
    p = np.zeros(len(V))
    for i, pair in pairs.items():
        c[i], p[i] = pair.c, pair.p
    A = lam * np.eye(V.shape[1]) + V.T @ (c[:, None] * V)
    b = V.T @ (c * p)
    return np.linalg.solve(A, np.eye(len(A))), np.linalg.solve(A, b)


@pytest.mark.parametrize("d", [1, 2, 8, 32, 64])
@pytest.mark.parametrize("seed", [17, 41, 97])
def test_replacements_against_independent_catalog(d, seed):
    rng = np.random.default_rng(seed)
    V = rng.normal(size=(d + 8, d)) / np.sqrt(d)
    space = FactorSpace(V, .1)
    pairs = {0: Pair(5, 1), 1: Pair(7, 0)}
    state = space.initialize(pairs)
    before = state.P.copy()
    for item, pair in [(2, Pair(1, 1)), (3, Pair(5, 1)), (0, Pair(9, 1)),
                       (1, Pair(3, 1)), (0, Pair(1, 0)), (3, Pair(5, 0))]:
        preview = space.preview(state, item, pair)
        child = space.commit(state, preview)
        pairs[item] = pair
        P, u = direct(V, .1, pairs)
        np.testing.assert_allclose(child.P, P, atol=1e-10, rtol=1e-8)
        np.testing.assert_allclose(child.u, u, atol=1e-10, rtol=1e-8)
        assert preview.self_shift == pytest.approx((u - state.u) @ V[item], abs=1e-10)
        assert np.min(np.linalg.eigvalsh(child.P)) > 0
        state = child
    assert before.shape == state.P.shape


def test_golden_dislike_and_first_positive():
    space = FactorSpace(np.eye(2), 1.)
    s = space.initialize({0: Pair(3, 1)})
    p = space.preview(s, 1, Pair(3, 1))
    child = space.commit(s, p)
    assert (p.delta, p.kappa, p.denominator, p.self_shift) == (2, 3, 2, .75)
    np.testing.assert_allclose(child.u, [.75, .75])
    space = FactorSpace(np.array([[1., 0.], [1., 1.]]), 1.)
    s = space.initialize({0: Pair(3, 1)})
    child = space.commit(s, space.preview(s, 1, Pair(3, 0)))
    assert child.u @ space.V[1] == pytest.approx(3 / 19)
    restored = space.commit(child, space.preview(child, 1, Pair(1, 0)))
    np.testing.assert_allclose(restored.u, s.u, atol=1e-12)


def test_ill_conditioned_state_uses_full_solve_instead_of_accumulating_drift():
    rng=np.random.default_rng(42)
    V=rng.normal(size=(12,1))@np.ones((1,4))+rng.normal(0,1e-7,(12,4))
    space=FactorSpace(V,1e-9);state=space.initialize({})
    assert not state.rank1_safe
    assert not space.from_history(np.array([0]),Confidence("C1")).rank1_safe
    pairs={}
    for i in range(12):
        pair=Pair(1000,1);pairs[i]=pair
        state=space.commit(state,space.preview(state,i,pair))
        expected_P,expected_u=direct(V,1e-9,pairs)
        np.testing.assert_array_equal(state.P,expected_P)
        np.testing.assert_array_equal(state.u,expected_u)
        assert state.rebuild_reason=="ill_conditioned_parent"


def test_constant_cache_branch_isolation_and_stale_preview():
    space = FactorSpace(np.array([[1., 0.], [1., 1.]]), .1)
    s = space.from_history(np.array([0]), Confidence("C1"))
    p = space.preview(s, 1, Pair(1, 1))
    a = space.commit(s, p)
    np.testing.assert_array_equal(a.P, s.P)
    np.testing.assert_allclose(a.u, s.u + space.constant_cache()[1][1])
    with pytest.raises(ValueError):
        space.commit(a, p)
    with pytest.raises(ValueError):
        FactorSpace(space.V[::-1], .1).commit(s, p)
    with pytest.raises(ValueError):
        a.P[0, 0] = 100
    with pytest.raises(TypeError):
        a.pairs[1] = Pair(5, 1)
    b = space.commit(s, space.preview(s, 1, Pair(6, 0)))
    np.testing.assert_allclose(s.u, direct(space.V, .1, {0: Pair(1, 1)})[1])
    assert not np.array_equal(a.u, b.u)


def test_confidence_identities_and_repeats():
    V = np.random.default_rng(42).normal(size=(8, 4))
    space = FactorSpace(V, .1)
    history = np.array([0, 0, 2, 3])
    c3 = space.from_history(history, Confidence("C3"))
    c4 = space.from_history(history, Confidence("C4"), np.ones(4))
    np.testing.assert_array_equal(c3.P, c4.P)
    np.testing.assert_array_equal(c3.u, c4.u)
    assert c3.pairs[0] == Pair(9, 1)
    c2 = space.from_history(history, Confidence("C2"))
    cb = space.from_history(history, Confidence("C3-bin", alpha=1))
    np.testing.assert_array_equal(c2.u, cb.u)
    for scheme in ["C0", "C1", "C2", "C3", "C4"]:
        cfg = Confidence(scheme)
        s = space.from_history(history, cfg)
        scores = space.score_many(s, np.arange(8), cfg, block_size=3)
        for i in range(8):
            old = s.pairs.get(i, Pair(cfg.background, 0))
            p = space.preview(s, i, cfg.positive(old))
            assert scores["self_shift"][i] == pytest.approx(p.self_shift)


def test_counted_als_one_iteration_matches_normal_equations():
    pairs = np.array([[0, 0], [0, 0], [0, 1], [1, 2]])
    seed, dim, alpha, lam = 17, 3, 4., .1
    rng = np.random.default_rng(seed)
    rng.normal(0, .05, (2, dim))
    V0 = rng.normal(0, .05, (3, dim))
    U, V = train_count_ials(pairs, 2, 3, dim, alpha, lam, 1, seed)
    np.testing.assert_allclose(U[0], direct(V0, lam, {0: Pair(9, 1), 1: Pair(5, 1)})[1])
    np.testing.assert_allclose(V[0], direct(U, lam, {0: Pair(9, 1)})[1])


def test_metric_denominator_duplicates_and_unreachable_targets():
    result = ranking_metrics([1, 2, 3], {2, 4}, 3)
    assert result["recall"] == .5
    assert result["ndcg"] == pytest.approx(.38685280723454163)
    assert ranking_metrics(list(range(10)), set(range(20)), 10)["recall"] == .5
    assert ranking_metrics([], {99})["recall"] == 0
    assert ranking_metrics([1], {99}, pool={1})["reachable_recall"] == 0
    with pytest.raises(ValueError):
        ranking_metrics([1, 1], {1})
    with pytest.raises(ValueError):
        ranking_metrics([1], set())
    assert stable_rank(np.array([4, 2]), np.array([0., 0.]), 2) == [2, 4]


def test_ties_and_frozen_boundary_future_label_invariance():
    e = Events(np.repeat([0, 1], 40), np.arange(80), np.tile(np.repeat(np.arange(20), 2), 2),
               np.ones(80, bool), np.ones(80), np.zeros(80, bool), "toy", True)
    for protocol in ["LLN", "GTS"]:
        split = split_events(e, protocol)
        for rows in split.user_rows.values():
            for time in np.unique(e.time[rows]):
                assert len(np.unique(split.roles[rows[e.time[rows] == time]])) == 1
        roots = split.roots("V")
        prefix = roots[0].prefix.copy()
        old = e.strength[prefix].copy()
        e.strength[split.roles == 3] = 999
        np.testing.assert_array_equal(old, e.strength[prefix])
