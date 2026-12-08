"""H6: dynamic user-embedding update rules (response-aware, recency-weighted fold-in)."""

from mf_mdp.dynamic.foldin import (
    DynamicFoldInConfig,
    DynamicUserTracker,
    Event,
    channel_state,
)

__all__ = ["DynamicFoldInConfig", "DynamicUserTracker", "Event", "channel_state"]
