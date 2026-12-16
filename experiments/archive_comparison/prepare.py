"""Prepare common splits once, preserving full catalogs and repeat counts."""
from __future__ import annotations

import argparse
from pathlib import Path
import time

import numpy as np
import pandas as pd
import scipy.sparse as sp

from common import finish_manifest, sha, write_json


def split_windows(users: np.ndarray, timestamps: np.ndarray, n_users: int,
                  protocol: str, ordinal_vk: bool = False) -> tuple[np.ndarray, dict]:
    """Inputs are sorted by user/time; LLN holds out 5+5, GTS keeps entire ties."""
    if protocol == "LLN":
        counts = np.bincount(users, minlength=n_users)
        starts = np.r_[0, np.cumsum(counts[:-1])]
        position = np.arange(len(users)) - starts[users]
        window = np.full(len(users), 2, dtype=np.int8)
        window[position < counts[users] - 5] = 1
        window[position < counts[users] - 10] = 0
        return window, {"n_valid": 5, "n_test": 5, "ties": "stable source order"}
    if protocol != "GTS":
        raise ValueError(protocol)
    if ordinal_vk:
        t1, t2 = 25 * 10**9 - 1, 26 * 10**9 - 1
    else:
        t1, t2 = np.quantile(timestamps, [.8, .9]).astype(np.int64)
    if t1 >= t2:
        raise ValueError("Invalid chronological cutoffs")
    window = np.where(timestamps <= t1, 0, np.where(timestamps <= t2, 1, 2)).astype(np.int8)
    return window, {"train_cutoff": int(t1), "valid_cutoff": int(t2),
                    "order": "official weeks0-24/25/26, not wall-clock GTS" if ordinal_vk else "global timestamp quantiles .8/.9"}


def save_split(out: Path, users: np.ndarray, items: np.ndarray, timestamps: np.ndarray,
               n_users: int, n_items: int, dataset: str, protocol: str, source: dict) -> None:
    out.mkdir(parents=True, exist_ok=False)
    window, cutoff = split_windows(users, timestamps, n_users, protocol, dataset.startswith("VK_"))
    counts = {}
    for label, code in (("history", 0), ("valid", 1), ("test", 2)):
        mask = window == code
        selected_users = users[mask]
        counts[label] = np.bincount(selected_users, minlength=n_users)
        offsets = np.r_[0, np.cumsum(counts[label])].astype(np.int64)
        selected_items = items[mask]
        np.save(out / f"{label}_offsets.npy", offsets)
        np.save(out / f"{label}_items.npy", selected_items)
        if label == "history":
            train = sp.csr_matrix((np.ones(len(selected_items)), (selected_users, selected_items)),
                                  shape=(n_users, n_items))
        del selected_users, selected_items, mask
    train.sort_indices()
    sp.save_npz(out / "train.npz", train, compressed=False)
    popularity = np.asarray(train.sum(0)).ravel()
    active = np.flatnonzero(popularity > 0)
    if dataset in ("YAMBDA", "VK_IP", "VK_UP"):
        pool = active[np.lexsort((active, -popularity[active]))][:5000]
    else:
        pool = active
    np.save(out / "pool.npy", np.sort(pool))
    eligible = {}
    for holdout in ("valid", "test"):
        ids = np.flatnonzero((counts["history"] >= 3) & (counts[holdout] > 0))
        np.save(out / f"{holdout}_users.npy", ids)
        eligible[holdout] = len(ids)
    meta = {"dataset": dataset, "protocol": protocol, "n_users": n_users, "n_items": n_items,
            "positive_events": len(users), "train_events": int(counts["history"].sum()),
            "train_unique_pairs": train.nnz, "active_items": len(active), "candidate_items": len(pool),
            "valid_events": int(counts["valid"].sum()), "test_events": int(counts["test"].sum()),
            "eligible": eligible, "cutoff": cutoff, "source": source,
            "feedback": "counts per user-item, c=1+40*count, binary target p=1",
            "targets": "all distinct holdout positives, including seen and out-of-pool targets",
            "factor_catalog": "full positive-event catalog; candidate cap does not reduce precision Gram",
            "source_code_sha256": sha(__file__)}
    write_json(out / "metadata.json", meta)
    finish_manifest(out)
    print(f"prepared {dataset}/{protocol}: {meta}", flush=True)


def load_frame(dataset: str, sources: dict) -> tuple[pd.DataFrame, dict]:
    source_path = Path(sources[dataset])
    meta = {"path": str(source_path), "sha256": sha(source_path)}
    if dataset == "ML-1M":
        frame = pd.read_csv(source_path, sep="::", engine="python", names=["user", "item", "rating", "time"])
        frame = frame.loc[frame.rating >= 4, ["user", "item", "time"]]
        meta["positive"] = "rating>=4"
    elif dataset == "KuaiRec":
        frame = pd.read_csv(source_path, usecols=["user_id", "video_id", "timestamp", "watch_ratio"])
        frame = frame.loc[frame.watch_ratio >= .8, ["user_id", "video_id", "timestamp"]]
        frame.columns = ["user", "item", "time"]
        meta["positive"] = "watch_ratio>=0.8; article threshold unspecified; archive-native uses2.0"
    elif dataset == "YAMBDA":
        frame = pd.read_parquet(source_path, columns=["uid", "item_id", "timestamp", "played_ratio_pct"])
        frame = frame.loc[frame.played_ratio_pct >= 80, ["uid", "item_id", "timestamp"]]
        frame.columns = ["user", "item", "time"]
        meta.update(positive="played_ratio_pct>=80", revision="4dcfdd370180347ac75f6ece07d76cac196e3da4",
                    variant="complete official50m listens source; no user subsampling")
    else:
        frame = pd.read_parquet(source_path, columns=["user", "item", "time", "positive"])
        frame = frame.loc[frame.positive, ["user", "item", "time"]]
        meta.update(positive="watch ratio>=.8 and no explicit dislike; pre-existing public approximation",
                    variant="approx top1pct within up0.001_ip0.001", ordinal_time=True)
    return frame, meta


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--output", required=True)
    p.add_argument("--datasets", default="ML-1M,KuaiRec,VK_IP,VK_UP,YAMBDA")
    p.add_argument("--source-config", required=True)
    args = p.parse_args()
    import json
    sources = json.loads(Path(args.source_config).read_text())
    root = Path(args.output)
    root.mkdir(parents=True, exist_ok=True)
    for dataset in args.datasets.split(","):
        started = time.monotonic()
        frame, source = load_frame(dataset, sources)
        source["positive_rows_before_time_filter"] = len(frame)
        invalid = frame.isna().any(axis=1)
        source["excluded_missing_user_item_or_time"] = int(invalid.sum())
        frame = frame.loc[~invalid].copy()
        del invalid
        raw_users, users = np.unique(frame.user.to_numpy(), return_inverse=True)
        raw_items, items = np.unique(frame.item.to_numpy(), return_inverse=True)
        timestamps = frame.time.to_numpy(dtype=np.int64)
        users, items = users.astype(np.int32), items.astype(np.int32)
        del frame
        order = np.lexsort((timestamps, users))
        users, items, timestamps = users[order], items[order], timestamps[order]
        del order
        for protocol in ("LLN", "GTS"):
            save_split(root / f"{dataset}_{protocol}", users, items, timestamps,
                       len(raw_users), len(raw_items), dataset, protocol, source)
        del users, items, timestamps, raw_users, raw_items
        print(f"finished preparation {dataset}: {time.monotonic()-started:.1f}s", flush=True)


if __name__ == "__main__":
    main()
