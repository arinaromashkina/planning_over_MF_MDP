"""Study metrics use the complete target denominator, unlike legacy metrics."""
from __future__ import annotations
import numpy as np


def ranking_metrics(ranking: list[int], targets: set[int], k: int = 10,
                    pool: set[int] | None = None) -> dict[str, float]:
    if k < 1 or len(ranking) != len(set(ranking)):
        raise ValueError("Positive K and unique ranking required")
    if not targets:
        raise ValueError("Empty targets are ineligible, not zero-quality roots")
    hits = np.array([i in targets for i in ranking[:k]], dtype=float)
    discount = 1. / np.log2(np.arange(2, len(hits) + 2))
    ideal = np.sum(1. / np.log2(np.arange(2, min(k, len(targets)) + 2)))
    result = {"recall": float(hits.sum() / len(targets)),
              "ndcg": float(hits @ discount / ideal)}
    if pool is not None:
        result["reachable_recall"] = min(k, len(targets & pool)) / len(targets)
        result["target_coverage"] = len(targets & pool) / len(targets)
    return result


def stable_rank(items: np.ndarray, scores: np.ndarray, k: int) -> list[int]:
    if not np.isfinite(scores).all() or len(items) != len(scores):
        raise ValueError("Invalid scores")
    return items[np.lexsort((items, -scores))][:k].tolist()


def paired_bootstrap(differences: np.ndarray, seed: int = 2026,
                     repeats: int = 10000, margin: float = 0.) -> dict[str, float]:
    """Input is already one value per user, averaged over all paired seeds."""
    d = np.asarray(differences, dtype=float)
    if d.ndim != 1 or len(d) == 0 or not np.isfinite(d).all():
        raise ValueError("Finite nonempty user differences required")
    rng = np.random.default_rng(seed)
    means = np.concatenate([d[rng.integers(len(d), size=(min(100, repeats - i), len(d)))].mean(1)
                            for i in range(0, repeats, 100)])
    effect = float(d.mean())
    p = (1 + np.sum(means - effect >= effect - margin)) / (repeats + 1)
    if np.all(d == 0) and margin == 0:
        p = 1.
    return {"delta": effect, "ci_low": float(np.quantile(means, .025)),
            "ci_high": float(np.quantile(means, .975)), "p_nominal": float(p),
            "n_users": len(d), "n_bootstrap": repeats}
