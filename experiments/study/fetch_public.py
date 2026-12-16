"""Pinned public source acquisition; no credentials and no demographic metadata.

VK approximations are early-week top-1% filters inside an official dense source
slice. They are explicitly NOT the paper's exact VK_IP/VK_UP datasets.
YAMBDA pilot uses an outcome-independent 1% hash of users from official 50M.
"""
from __future__ import annotations
import argparse
from pathlib import Path
import hashlib
import json
import urllib.request
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from common import sha, write_json

YAM_REV = "4dcfdd370180347ac75f6ece07d76cac196e3da4"
VK_REV = "084a18386e149a454dd6dbe0123478e75c6b09ce"
OFFLINE = False


def download(root: Path, repo: str, revision: str, name: str) -> Path:
    dest = root / repo.split("/")[1] / name
    dest.parent.mkdir(parents=True, exist_ok=True)
    if not dest.exists():
        if OFFLINE:
            raise FileNotFoundError(f"Offline preparation requires existing file: {dest}")
        url = f"https://huggingface.co/datasets/{repo}/resolve/{revision}/{name}"
        print("download", repo, name, flush=True)
        tmp = dest.with_suffix(dest.suffix + ".partial")
        urllib.request.urlretrieve(url, tmp)
        tmp.replace(dest)
    return dest


def yambda(root: Path) -> None:
    path = download(root, "yandex/yambda", YAM_REV, "flat/50m/listens.parquet")
    out = root / "YAMBDA_pilot.parquet"
    if out.exists():
        return
    pieces, decisions = [], {}
    cols = ["uid", "item_id", "timestamp", "played_ratio_pct", "is_organic"]
    for batch in pq.ParquetFile(path).iter_batches(batch_size=250000, columns=cols):
        df = batch.to_pandas()
        for u in df.uid.unique():
            if int(u) not in decisions:
                decisions[int(u)] = int(hashlib.sha256(f"yambda-pilot-v1|{u}".encode()).hexdigest(), 16) % 100 == 17
        df = df.loc[df.uid.map(decisions)].copy()
        if len(df):
            pieces.append(df)
    df = pd.concat(pieces, ignore_index=True)
    norm = pd.DataFrame({"user": df.uid, "item": df.item_id, "time": df.timestamp.astype(float),
                         "positive": df.played_ratio_pct >= 80, "strength": (df.played_ratio_pct / 100).clip(0, 1),
                         "negative": False, "is_organic": df.is_organic,
                         "strength_raw": df.played_ratio_pct / 100})
    norm.to_parquet(out, index=False)
    write_json(root / "YAMBDA_manifest.json", {"repository": "yandex/yambda", "revision": YAM_REV,
        "source": str(path), "sha256": sha(path), "prepared_sha256": sha(out),
        "rows": len(norm), "users": int(norm.user.nunique()), "items": int(norm.item.nunique()),
        "variant": "official_50m_listens_user_hash_1pct_pilot", "R": True, "S": True, "E": False,
        "time_semantics": "globally ordered 5-second bins; no conversion needed for ordinal splitting",
        "limitation": "Listening events are not the denominator of all recommendation exposures"})


def vk(root: Path) -> None:
    base = "subsamples/up0.001_ip0.001"
    train_files = [download(root, "deepvk/VK-LSVD", VK_REV, f"{base}/train/week_{week:02}.parquet") for week in range(25)]
    remaining = int(.6 * sum(pq.ParquetFile(p).metadata.num_rows for p in train_files))
    count_frames = []
    for week, path in enumerate(train_files):
        if remaining <= 0: break
        frame = pd.read_parquet(path, columns=["user_id", "item_id"])
        take = min(remaining, len(frame)); remaining -= take
        count_frames.append(frame.iloc[:take]); factor_cutoff = week * 1_000_000_000 + take
    df = pd.concat(count_frames, ignore_index=True)
    def top(col):
        counts = df.groupby(col).size().reset_index(name="count").sort_values(["count", col], ascending=[False, True])
        return set(counts[col].iloc[:max(1, int(np.ceil(.01 * len(counts))))].tolist())
    top_users, top_items = top("user_id"), top("item_id")
    meta = download(root, "deepvk/VK-LSVD", VK_REV, "metadata/items_metadata.parquet")
    durations = pd.read_parquet(meta, columns=["item_id", "duration"]).set_index("item_id").duration
    pieces = {"VK_IP": [], "VK_UP": []}
    sources = []
    attrition = {"invalid_duration": 0, "conflict": 0}
    for week in range(27):
        part = "train" if week < 25 else "validation" if week == 25 else "test"
        path = download(root, "deepvk/VK-LSVD", VK_REV, f"{base}/{part}/week_{week:02}.parquet")
        df = pd.read_parquet(path, columns=["user_id", "item_id", "timespent", "like", "dislike"])
        sources.append({"path": str(path), "sha256": sha(path), "rows": len(df)})
        df["order"] = week * 1_000_000_000 + np.arange(len(df), dtype=np.int64)
        for dataset, mask in (("VK_IP", df.item_id.isin(top_items)), ("VK_UP", df.user_id.isin(top_users))):
            selected = df.loc[mask].copy()
            selected["duration"] = selected.item_id.map(durations)
            conflict = selected.like & selected.dislike
            valid = (selected.duration > 0) & selected.duration.notna() & ~conflict
            attrition["invalid_duration"] += int((~(selected.duration > 0)).sum())
            attrition["conflict"] += int(conflict.sum())
            selected = selected.loc[valid]
            ratio = selected.timespent / selected.duration
            pieces[dataset].append(pd.DataFrame({"user": selected.user_id, "item": selected.item_id,
                "time": selected.order.astype(float), "positive": (ratio >= .8) & ~selected.dislike,
                "strength": ratio.clip(0, 1), "strength_raw": ratio, "negative": selected.dislike,
                "like": selected.like, "week": week, "official_split": 0 if week < 25 else week - 24,
                "factor_end_order": factor_cutoff}))
        print("VK prepared week", week, flush=True)
    for dataset, parts in pieces.items():
        norm = pd.concat(parts, ignore_index=True)
        out = root / f"{dataset}_approx_v2.parquet"
        norm.to_parquet(out, index=False)
        write_json(root / f"{dataset}_manifest_v2.json", {"repository": "deepvk/VK-LSVD", "revision": VK_REV,
            "variant": "approx_early60pct_train_top1pct_within_up0.001_ip0.001", "sources": sources,
            "factor_end_order": factor_cutoff,
            "metadata_sha256": sha(meta), "prepared_sha256": sha(out), "rows": len(norm),
            "users": int(norm.user.nunique()), "items": int(norm.item.nunique()), "attrition": attrition,
            "R": True, "E": True, "S": True, "D": True, "W": True, "P": False,
            "order_semantics": "week and source row ordinal, not a wall-clock timestamp",
            "limitation": "Official base popularity selection uses full train ranks; LLN is conditional on that selection"})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(); parser.add_argument("--root", default="data/public")
    parser.add_argument("--dataset", choices=["YAMBDA", "VK", "all"], default="all")
    parser.add_argument("--offline", action="store_true", help="Forbid all network downloads")
    args = parser.parse_args(); root = Path(args.root); root.mkdir(parents=True, exist_ok=True)
    OFFLINE = args.offline
    if args.dataset in ("YAMBDA", "all"):
        yambda(root)
    if args.dataset in ("VK", "all"):
        vk(root)
