"""Run explicitly in the isolated comparison environment with archive inputs."""
import importlib
from pathlib import Path

import numpy as np
import pytest
import scipy.sparse as sp

from common import ROOT, RestrictedArchiveIndex, archive_import, paper_state
from native import capture_run
from prepare import split_windows


@pytest.fixture(scope="module")
def archive():
    path = ROOT / "vendor_archive"
    if not path.exists():
        path = ROOT / "outputs/author_reproduction/original"
    return archive_import(path)


def test_counted_paper_state_matches_dense_objective():
    V = np.random.default_rng(42).normal(size=(14, 5))
    history = np.array([1, 1, 1, 4, 9])
    counts = np.bincount(history, minlength=len(V))
    c, p = 1 + 40 * counts, counts > 0
    A = V.T @ (c[:, None] * V) + .1 * np.eye(5)
    b = V.T @ (c * p)
    state = paper_state(V, history, 40., .1, V.T @ V)
    np.testing.assert_allclose(state.u, np.linalg.solve(A, b), atol=1e-12)
    np.testing.assert_allclose(state.P @ A, np.eye(5), atol=1e-12)
    assert state.consumed == (1, 4, 9)


def test_archive_counted_training_matches_dense_one_iteration(archive):
    ratings = np.array([[3., 0, 1, 0], [0, 2, 1, 0], [1, 0, 0, 2]])
    cfg = dict(factors=3, reg=.2, alpha=4., iterations=1, seed=7)
    model = archive.als.train_ials(sp.csr_matrix(ratings), **cfg)
    rng = np.random.default_rng(7)
    rng.standard_normal((3, 3))
    V0 = .01 * rng.standard_normal((4, 3))
    C, preference = 1 + 4 * ratings, ratings > 0
    U = np.array([np.linalg.solve(V0.T @ np.diag(C[u]) @ V0 + .2 * np.eye(3),
                                 V0.T @ (C[u] * preference[u])) for u in range(3)])
    V = np.array([np.linalg.solve(U.T @ np.diag(C[:, i]) @ U + .2 * np.eye(3),
                                 U.T @ (C[:, i] * preference[:, i])) for i in range(4)])
    np.testing.assert_allclose(model.item_factors, V, atol=1e-12)


def test_archive_index_adapter_uses_global_ids_and_exclusions(archive):
    V = np.random.default_rng(5).normal(size=(18, 5))
    pool = np.array([13, 1, 9, 4, 7])
    query = np.random.default_rng(2).normal(size=5)
    index = RestrictedArchiveIndex(archive.index.VectorIndex, V, pool)
    eligible = [i for i in pool if i not in {1, 12}]
    expected = sorted(eligible, key=lambda i: -float(V[i] @ query))
    assert index.search(query, 10, {1, 12}) == expected


def test_capture_does_not_change_archive_results(archive):
    experiment = importlib.import_module("mctsals.experiment")
    inter = archive.datasets.make_synthetic(n_users=20, n_items=40, sessions_len=(7, 10), seed=3)
    cfg = experiment.ExperimentConfig(factors=4, als_iters=2, K=3, n_test=2, max_users=3)
    cfg.mcts = archive.planner.MCTSConfig(n_iterations=8, expand_l=4, horizon=3)
    plain = experiment.run(inter, cfg, methods=("static", "greedy", "mcts"))
    captured, rankings = capture_run(experiment, inter, cfg)
    assert plain["aggregate"] == captured["aggregate"]
    assert plain["rows"] == captured["rows"]
    assert all(len(v) == 3 for v in rankings.values())


def test_lln_positions_keep_exact_last_five_blocks():
    users = np.repeat([0, 1], [16, 14])
    times = np.r_[np.arange(16), np.arange(14)]
    window, _ = split_windows(users, times, 2, "LLN")
    assert np.bincount(window[users == 0]).tolist() == [6, 5, 5]
    assert np.bincount(window[users == 1]).tolist() == [4, 5, 5]


def test_gts_whole_timestamp_groups_and_vk_official_weeks():
    times = np.repeat(np.arange(20), 3)
    users = np.zeros(len(times), dtype=int)
    window, _ = split_windows(users, times, 1, "GTS")
    for t in np.unique(times):
        assert len(np.unique(window[times == t])) == 1
    vk_time = np.array([24_999_999_999, 25_000_000_000, 25_999_999_999, 26_000_000_000])
    window, _ = split_windows(np.zeros(4, dtype=int), vk_time, 1, "GTS", True)
    assert window.tolist() == [0, 1, 1, 2]
