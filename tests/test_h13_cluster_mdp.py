"""H13 invariants: k-means and the cluster-dynamics measurement.

Covers (design doc docs/H13_LEVERAGE_RESTORATION_DESIGN.md sec. 6):
- kmeans recovers planted clusters (adjusted agreement), handles K=1 and empty
  reseeding, deterministic per seed;
- the gate's logistic measurement recovers a planted assimilation sign (positive
  own_recent coefficient when y depends on recent own-cluster exposure) and ~0
  when outcomes are independent of recent exposure.
"""

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "experiments" / "h13"))

from mf_mdp.cluster import kmeans
import run_cluster_dynamics_gate as gate


def test_kmeans_recovers_planted_clusters():
    rng = np.random.default_rng(0)
    centers_true = np.array([[3.0, 0.0], [-3.0, 0.0], [0.0, 3.0]])
    X = np.vstack([c + rng.normal(0, 0.3, (100, 2)) for c in centers_true])
    true_labels = np.repeat(np.arange(3), 100)
    labels, centers = kmeans(X, 3, seed=0)
    # map each found center to the nearest true center, then score accuracy
    match = ((centers[:, None, :] - centers_true[None, :, :]) ** 2).sum(axis=2).argmin(axis=1)
    acc = float((true_labels == match[labels]).mean())
    assert acc > 0.95
    labels2, _ = kmeans(X, 3, seed=0)
    assert np.array_equal(labels, labels2)  # deterministic per seed


def test_kmeans_edge_cases():
    X = np.random.default_rng(1).normal(0, 1, (20, 4))
    labels, centers = kmeans(X, 1, seed=0)
    assert (labels == 0).all() and centers.shape == (1, 4)
    labels, centers = kmeans(X, 5, seed=0)
    assert len(np.unique(labels)) >= 4  # no cluster collapse


def _synthetic_users(n_users, n_events, effect, seed=0):
    """Event streams over 4 clusters; y depends on recent own-cluster count if
    effect != 0 (assimilation-like), plus a cluster base-rate spread."""
    rng = np.random.default_rng(seed)
    base = np.array([0.7, 0.5, 0.3, 0.2])
    users = []
    for _ in range(n_users):
        cl_seq = rng.integers(0, 4, n_events)
        ys = np.zeros(n_events)
        recent = []
        for j, c in enumerate(cl_seq):
            p = base[c] + effect * sum(1 for cc in recent[-20:] if cc == c) / 20.0
            ys[j] = float(rng.random() < np.clip(p, 0.01, 0.99))
            recent.append(c)
        it = cl_seq  # item id == cluster id for the synthetic case
        users.append((np.arange(n_events, dtype=float), it, ys.astype(int),
                      np.zeros(n_events)))
    return users, base


def test_gate_measurement_recovers_planted_sign():
    users, base = _synthetic_users(60, 400, effect=0.6, seed=0)
    item_cluster = np.arange(4)  # identity clustering
    cluster_base = base
    log_pop = np.zeros(4)
    user_base = np.full(len(users), 0.4)
    res = gate.measure(users, lambda ui, t: np.ones(len(t), bool), item_cluster,
                       cluster_base, log_pop, user_base, len(users))
    assert res["coef"]["own_recent"] > 0.3
    assert res["own_recent_ci95"][0] > 0


def test_gate_measurement_null_when_no_effect():
    users, base = _synthetic_users(60, 400, effect=0.0, seed=1)
    item_cluster = np.arange(4)
    cluster_base = base
    log_pop = np.zeros(4)
    user_base = np.full(len(users), 0.4)
    res = gate.measure(users, lambda ui, t: np.ones(len(t), bool), item_cluster,
                       cluster_base, log_pop, user_base, len(users))
    lo, hi = res["own_recent_ci95"]
    assert lo <= 0 <= hi or abs(res["coef"]["own_recent"]) < 0.1


# --------------------------------------------------------------------------- H13 E13-2
def test_cluster_mcts_mask_determinism_reuse():
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
    from mf_mdp.cluster.cluster_mcts import (ClusterMCTSConfig,
                                            cluster_mcts_best_action)
    rng = np.random.default_rng(0)
    d, K = 8, 6
    G = rng.normal(0, 1, (K, d))
    G /= np.linalg.norm(G, axis=1, keepdims=True)
    A = 0.1 * np.eye(d) + G.T @ G
    P = np.linalg.inv(A)
    u = rng.normal(0, 1, d)
    cfg = ClusterMCTSConfig(n_simulations=40, horizon=4, expansion_width=4)
    allowed = np.array([True, False, True, False, True, False])
    a1 = cluster_mcts_best_action(G, P, u, allowed, cfg)
    a2 = cluster_mcts_best_action(G, P, u, allowed, cfg)
    assert a1 in (0, 2, 4) and a1 == a2  # mask respected, deterministic
    assert cluster_mcts_best_action(G, P, u, np.zeros(K, bool), cfg) == -1
    # reusable actions: with a single allowed cluster the tree still expands deeply
    only = np.array([False, False, True, False, False, False])
    assert cluster_mcts_best_action(G, P, u, only, cfg) == 2


def test_cluster_episode_static_order_and_retrieval():
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "experiments" / "h13"))
    import run_cluster_mdp_replay as r13
    import run_kuairec_foldin as e5

    d, K = 8, 3
    rng = np.random.default_rng(0)
    G = rng.normal(0, 1, (K, d))
    G /= np.linalg.norm(G, axis=1, keepdims=True)
    A_base_cl = e5.IALS_CFG.lam * np.eye(d) + G.T @ G
    gnorm = np.linalg.norm(G, axis=1)
    # items 0..3 live; queues: c0 -> [0, 1], c1 -> [2], c2 -> [3]
    queues0 = {0: [0, 1], 1: [2], 2: [3]}
    cand = np.array([0, 1, 2, 3])
    cand_y = np.array([1, 0, 1, 0])
    cand_wr = np.ones(4)
    pos = np.arange(4)
    root_cl_cos = np.array([0.9, 0.8, 0.7])
    pop_order = np.array([0, 1, 2])
    st0 = r13.init_state(G, A_base_cl, np.array([0, 1]), np.array([1, 1]), 0.0)
    J, wr = r13.cluster_episode("cluster_static", K, G, queues0, root_cl_cos,
                                pop_order, st0, cand_y, cand_wr, pos, 4)
    # static order: c0 (item0, y=1), c0 (item1, y=0), c1 (item2, y=1), c2 (item3, y=0)
    assert J == pytest.approx(0.5)
    # greedy follows the same root ranking at the start (state barely moves)
    J2, _ = r13.cluster_episode("cluster_greedy", K, G, queues0, root_cl_cos,
                                pop_order, st0, cand_y, cand_wr, pos, 4)
    assert 0.0 <= J2 <= 1.0
