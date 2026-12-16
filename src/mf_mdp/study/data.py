"""F/L/V/T chronological partitions with complete timestamp groups.

Targets retain cold items. Only F positives establish the factor catalog.
All observed events mask LIST candidates, including nonpositive ratings.
"""
from __future__ import annotations
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
import numpy as np


@dataclass
class Events:
    user: np.ndarray
    item: np.ndarray
    time: np.ndarray
    positive: np.ndarray
    strength: np.ndarray
    negative: np.ndarray
    dataset: str
    exposure_known: bool
    official_split: np.ndarray | None = None
    official_factor_cutoff: float | None = None

    def __post_init__(self) -> None:
        n = len(self.user)
        if any(len(x) != n for x in (self.item, self.time, self.positive, self.strength, self.negative)):
            raise ValueError("Event columns must align")
        if not np.isfinite(self.time).all():
            raise ValueError("Missing event order cannot be invented")


@dataclass
class Root:
    user: int
    root_id: str
    prefix: np.ndarray
    target_rows: np.ndarray
    targets: set[int]
    role: str


@dataclass
class Split:
    events: Events
    protocol: str
    roles: np.ndarray  # -1 excluded, 0 F, 1 L, 2 V, 3 T
    user_rows: dict[int, np.ndarray]
    boundaries: dict
    id: str

    def roots(self, role: str = "V", min_history: int = 5) -> list[Root]:
        code = {"V": 2, "T": 3}[role]
        roots = []
        for user, rows in self.user_rows.items():
            prefix = rows[(self.roles[rows] >= 0) & (self.roles[rows] < code)]
            target_rows = rows[(self.roles[rows] == code) & self.events.positive[rows]]
            targets = set(self.events.item[target_rows].tolist()) - set(self.events.item[prefix].tolist())
            if len(set(self.events.item[prefix[self.events.positive[prefix]]].tolist())) >= min_history and targets:
                roots.append(Root(user, f"{user}:{role}", prefix, target_rows, targets, role))
        return roots


def load_events(path: str | Path, dataset: str) -> Events:
    """Pandas is an experiment-only optional dependency, not a core dependency."""
    import pandas as pd
    path = Path(path)
    if dataset == "ML-1M":
        df = pd.read_csv(path, sep="::", engine="python", header=None,
                         names=["user", "item", "rating", "time"])
        return Events(df.user.to_numpy(), df.item.to_numpy(), df.time.to_numpy(),
                      (df.rating >= 4).to_numpy(), (df.rating / 5).to_numpy(),
                      np.zeros(len(df), bool), dataset, False)
    if dataset == "KuaiRec":
        df = pd.read_csv(path, usecols=["user_id", "video_id", "timestamp", "watch_ratio",
                                       "play_duration", "video_duration"])
        valid = (df.video_duration > 0) & df.watch_ratio.notna() & df.timestamp.notna()
        df = df.loc[valid]
        return Events(df.user_id.to_numpy(), df.video_id.to_numpy(), df.timestamp.to_numpy(),
                      (df.watch_ratio >= .8).to_numpy(), df.watch_ratio.clip(0, 1).to_numpy(),
                      np.zeros(len(df), bool), dataset, True)
    # Download preparation creates this normalized, documented event interface.
    df = pd.read_parquet(path)
    return Events(df.user.to_numpy(), df.item.to_numpy(), df.time.to_numpy(),
                  df.positive.to_numpy(bool), df.strength.to_numpy(float),
                  df.negative.to_numpy(bool), dataset, dataset.startswith("VK_"),
                  df.official_split.to_numpy(int) if "official_split" in df else None,
                  float(df.factor_end_order.iloc[0]) if "factor_end_order" in df else None)


def split_events(events: Events, protocol: str, holdout: int = 5) -> Split:
    order = np.lexsort((np.arange(len(events.user)), events.time, events.user))
    users, starts = np.unique(events.user[order], return_index=True)
    groups = {int(u): r for u, r in zip(users, np.split(order, starts[1:]))}
    roles = np.full(len(order), -1, np.int8)
    boundaries = {}
    if protocol == "GTS":
        if events.official_split is not None:
            source_roles = events.official_split
            training = np.sort(events.time[source_roles == 0])
            if not len(training):
                raise ValueError("No official training events")
            f = events.official_factor_cutoff if events.official_factor_cutoff is not None else training[int(.6 * len(training))]
            roles[source_roles == 0] = (events.time[source_roles == 0] >= f).astype(np.int8)
            roles[source_roles == 1] = 2
            roles[source_roles == 2] = 3
            boundaries = {"F_end_order": float(f), "official_validation": "week25", "official_test": "week26"}
            h = sha256(events.dataset.encode() + protocol.encode() + roles.tobytes())
            for arr in (events.user, events.item, events.time):
                h.update(arr.tobytes())
            return Split(events, protocol, roles, groups, boundaries, h.hexdigest())
        times = np.sort(events.time)
        v, t = times[int(.8 * len(times))], times[int(.9 * len(times))]
        training = times[times < v]
        if not len(training):
            raise ValueError("No training events before global validation boundary")
        f = training[int(.6 * len(training))]
        roles[:] = np.searchsorted([f, v, t], events.time, side="right")
        boundaries = {"F_end": float(f), "V_start": float(v), "T_start": float(t)}
    elif protocol == "LLN":
        excluded = 0
        for user, rows in groups.items():
            positives = rows[events.positive[rows]]
            if len(positives) <= 2 * holdout:
                excluded += 1
                continue
            v, t = events.time[positives[-2 * holdout]], events.time[positives[-holdout]]
            training = rows[events.time[rows] < v]
            if v >= t or not len(training):
                excluded += 1
                continue
            f = events.time[training[int(.6 * len(training))]]
            roles[rows] = np.searchsorted([f, v, t], events.time[rows], side="right")
        boundaries = {"holdout_positive_events": holdout, "excluded_users": excluded,
                      "tie_rule": "entire_group_to_later_window"}
    else:
        raise ValueError("Protocol must be LLN or GTS")
    h = sha256(events.dataset.encode() + protocol.encode() + roles.tobytes())
    for arr in (events.user, events.item, events.time):
        h.update(arr.tobytes())
    return Split(events, protocol, roles, groups, boundaries, h.hexdigest())


def training_role(dataset: str, user: int) -> str:
    family = "VK-LSVD" if dataset.startswith("VK_") else dataset
    value = int(sha256(f"{family}|{user}|mfmdp-study-v1".encode()).hexdigest(), 16) % 100
    return "world" if value < 60 else "judge" if value < 80 else "policy"


def factor_training(split: Split) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    e = split.events
    fit = np.flatnonzero((split.roles == 0) & e.positive)
    users, u = np.unique(e.user[fit], return_inverse=True)
    items, i = np.unique(e.item[fit], return_inverse=True)
    return np.column_stack((u, i)), users, items


def history_for_root(events: Events, rows: np.ndarray, item_map: dict[int, int]) -> tuple[np.ndarray, np.ndarray]:
    positive = rows[events.positive[rows]]
    known = np.array([int(r) for r in positive if int(events.item[r]) in item_map], dtype=int)
    return (np.array([item_map[int(events.item[r])] for r in known], dtype=int), events.strength[known])
