"""Cluster-level MF-MDP components (H13): k-means over item factors, cluster
posterior state, cluster-level planning. Design: docs/H13_LEVERAGE_RESTORATION_DESIGN.md
(workspace root)."""

from mf_mdp.cluster.kmeans import kmeans

__all__ = ["kmeans"]
