"""H11 — value alignment: internal planner value vs realized outcomes.

Design doc: docs/H11_VALUE_ALIGNMENT_DESIGN.md (workspace root). Components:
- metrics: candidate-level alignment (Spearman / AUC, no scipy);
- masked_mcts: Plan-K readout restricted to the replay-feasible candidate set;
- ranker: logistic calibration of internal value components (aligned ranker).
"""

from mf_mdp.alignment.metrics import auc, midranks, spearman
from mf_mdp.alignment.masked_mcts import MaskedMCTSConfig, masked_mcts_best_action
from mf_mdp.alignment.ranker import FEATURE_NAMES, AlignedRanker, internal_features

__all__ = [
    "auc",
    "midranks",
    "spearman",
    "MaskedMCTSConfig",
    "masked_mcts_best_action",
    "FEATURE_NAMES",
    "AlignedRanker",
    "internal_features",
]
