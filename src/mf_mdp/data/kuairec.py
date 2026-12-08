"""KuaiRec loader (small_matrix: the fully-observed user x item matrix).

Dataset: Gao et al. 2022, "KuaiRec: A Fully-observed Dataset and Insights for Evaluating
Recommender Systems" (Zenodo record 18164998, downloaded 2026-12-05).

Matrix choice (data audit 2026-12-05): the KuaiRec release ships two matrices. Despite
the name, `big_matrix.csv` is the LARGE SPARSE log (12.53M rows, 7,176 users x 10,728
items, 13.4% pair coverage, re-watches present) — unobserved pairs dominate, so the H6
critical rule cannot be enforced there. `small_matrix.csv` is the FULLY-OBSERVED matrix
(4.68M rows over 1,411 users x 3,327 items, one row per pair, no re-watches): 95.7% of
pairs carry a valid (timestamp, watch_ratio); the remaining 4.3% (182k rows) have empty
response fields and are DROPPED by the loader (documented). E5 runs on small_matrix.

Exposure semantics: every kept (user, video) pair is a confirmed exposure with an
observed watch_ratio, so watch_ratio-derived labels are valid observed responses. The
H6 critical rule ("unexposed is never a negative") holds by construction: unobserved
pairs are never scored and never enter any channel.

Label rule (pre-registered in docs/H6_KUAIREC_PROTOCOL.md sec. 3):
    y = 1  iff watch_ratio >= TAU_POS (1.0, "finished the video");
    y = 0  iff watch_ratio <  TAU_NEG (0.5, "skip");
    the middle band [TAU_NEG, TAU_POS) is EXPOSED-BUT-AMBIGUOUS (label -1): it enters
    neither the positive nor the negative channel of any H6 arm (ambiguity is not a
    negative). `labels()` returns int8 codes {1, 0, -1}.

Schema: user_id, video_id, play_duration, video_duration, time, date, timestamp,
watch_ratio. `timestamp` is epoch SECONDS (float); user/video ids are the original
(non-contiguous) KuaiRec ids — remapped to contiguous indices here.
"""

from __future__ import annotations

import csv
import os
from dataclasses import dataclass
from pathlib import Path

import numpy as np

TAU_POS = 1.0
TAU_NEG = 0.5

BIG_MATRIX_FIELDS = ["user_id", "video_id", "play_duration", "video_duration",
                     "watch_ratio", "timestamp"]


@dataclass
class KuaiRecMatrix:
    user_idx: np.ndarray  # contiguous user ids, int64
    video_idx: np.ndarray  # contiguous video ids, int64
    watch_ratio: np.ndarray  # float64, observed play_duration / video_duration
    time_s: np.ndarray  # int64 epoch seconds
    play_duration: np.ndarray  # int64 ms
    video_duration: np.ndarray  # int64 ms
    n_users: int
    n_videos: int
    n_skipped: int = 0  # rows dropped for missing timestamp/watch_ratio

    def labels(self, tau_pos: float = TAU_POS, tau_neg: float = TAU_NEG) -> np.ndarray:
        """int8 labels: 1 positive, 0 observed negative, -1 exposed-but-ambiguous."""
        y = np.full(len(self.watch_ratio), -1, dtype=np.int8)
        y[self.watch_ratio >= tau_pos] = 1
        y[self.watch_ratio < tau_neg] = 0
        return y


def _data_root() -> Path:
    root = Path(os.environ.get("MFMDP_DATA_ROOT", "./data")) / "KuaiRec"
    # the Zenodo zip unpacks as "KuaiRec 2.0/data/" (renamed to KuaiRec/ on our hosts)
    for cand in (root, root / "data", root / "KuaiRec", root / "KuaiRec" / "data"):
        if (cand / "small_matrix.csv").exists():
            return cand
    return root


def load_small_matrix(path: Path | None = None) -> KuaiRecMatrix:
    """Parse small_matrix.csv into arrays with contiguous id mappings.

    Rows with empty timestamp or watch_ratio are dropped (counted in `n_skipped`).
    Rows are kept in file order; callers sort as needed. The audit found exactly one
    row per (user, video) pair; `dedup_first` in the experiment runner remains as a
    safety net and is asserted to be a no-op by the loader test.
    """
    path = path or (_data_root() / "small_matrix.csv")
    cols = {k: [] for k in BIG_MATRIX_FIELDS}
    skipped = 0
    with open(path) as f:
        reader = csv.DictReader(f)
        for row in reader:
            if not row["timestamp"] or not row["watch_ratio"]:
                skipped += 1
                continue
            for k in cols:
                cols[k].append(float(row[k]) if k == "watch_ratio" else int(float(row[k])))
    u_raw = np.asarray(cols["user_id"], dtype=np.int64)
    v_raw = np.asarray(cols["video_id"], dtype=np.int64)
    _, u_idx = np.unique(u_raw, return_inverse=True)
    _, v_idx = np.unique(v_raw, return_inverse=True)
    return KuaiRecMatrix(
        user_idx=u_idx.astype(np.int64),
        video_idx=v_idx.astype(np.int64),
        watch_ratio=np.asarray(cols["watch_ratio"], dtype=np.float64),
        time_s=np.asarray(cols["timestamp"], dtype=np.int64),
        play_duration=np.asarray(cols["play_duration"], dtype=np.int64),
        video_duration=np.asarray(cols["video_duration"], dtype=np.int64),
        n_users=int(u_idx.max()) + 1,
        n_videos=int(v_idx.max()) + 1,
        n_skipped=skipped,
    )
