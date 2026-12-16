"""Prepare complete official VK slices and a predeclared KuaiRec matrix/label grid."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "experiments/archive_comparison"))
from common import finish_manifest, sha, write_json
from prepare import save_split


def vk_positive(timespent, duration, dislike):
    """Integer comparison avoids uint8 overflow and undefined watch ratios."""
    duration = np.asarray(duration, dtype=np.int32)
    spent = np.asarray(timespent, dtype=np.int32)
    return (duration > 0) & (5 * spent >= 4 * duration) & ~np.asarray(dislike, dtype=bool)


def milliseconds(seconds):
    seconds = np.asarray(seconds, dtype=np.float64)
    assert np.isfinite(seconds).all()
    return np.rint(seconds * 1000).astype(np.int64)


def vk_events(root: Path, variant: str, output: Path, downloads: dict):
    subset = {"VK_IP_official": "ur0.01_ip0.01", "VK_UP_official": "up0.01_ir0.01"}[variant]
    expected_rows = {"VK_IP_official": 191625941, "VK_UP_official": 38404921}[variant]
    selected = [r for r in downloads["files"] if r["path"].startswith(f"subsamples/{subset}/")]
    assert len(selected) == 27
    metadata_row = next(r for r in downloads["files"] if r["path"] == "metadata/items_metadata.parquet")
    assert sha(root / metadata_row["path"]) == metadata_row["sha256"]
    metadata = pq.read_table(root / metadata_row["path"], columns=["item_id", "duration"])
    item_ids, lengths = [metadata.column(k).to_numpy() for k in ("item_id", "duration")]
    durations = np.full(int(item_ids.max()) + 1, -1, dtype=np.int16)
    durations[item_ids] = lengths
    del metadata, item_ids, lengths
    totals = {"raw_rows": 0, "positive_rows": 0, "invalid_duration": 0, "explicit_dislike": 0}
    weeks = []
    output.parent.mkdir(parents=True, exist_ok=True)
    schema = pa.schema([("user", pa.uint32()), ("item", pa.uint32()), ("time", pa.int64())])
    with pq.ParquetWriter(output, schema, compression="zstd") as writer:
        for row in sorted(selected, key=lambda r: int(Path(r["path"]).stem.split("_")[1])):
            path = root / row["path"]
            assert sha(path) == row["sha256"], path
            week = int(path.stem.split("_")[1])
            offset, n_positive = 0, 0
            for batch in pq.ParquetFile(path).iter_batches(batch_size=500000, columns=["user_id", "item_id", "timespent", "dislike"]):
                assert all(batch.column(j).null_count == 0 for j in range(batch.num_columns))
                values = {name: batch.column(j).to_numpy(zero_copy_only=False) for j, name in enumerate(batch.schema.names)}
                assert values["item_id"].max() < len(durations)
                duration = durations[values["item_id"]]
                keep = vk_positive(values["timespent"], duration, values["dislike"])
                time = week * 10**9 + offset + np.arange(len(batch), dtype=np.int64)
                writer.write_table(pa.Table.from_pydict({"user": values["user_id"][keep],
                    "item": values["item_id"][keep], "time": time[keep]}, schema=schema))
                n_positive += int(keep.sum())
                totals["invalid_duration"] += int((duration <= 0).sum())
                totals["explicit_dislike"] += int(values["dislike"].sum())
                offset += len(batch)
            assert offset < 10**9
            totals["raw_rows"] += offset
            totals["positive_rows"] += n_positive
            weeks.append({"week": week, "rows": offset, "positive_rows": n_positive})
            print(variant, "week", week, "rows", offset, "positive", n_positive, flush=True)
    assert totals["raw_rows"] == expected_rows, (totals, expected_rows)
    source = {"repo": downloads["repo"], "revision": downloads["revision"], "subset": subset,
              "variant": "complete_official_published_slice; article's exact slice unconfirmed",
              "positive": "timespent/duration>=0.8, duration>0, no explicit dislike",
              "time": "official weekly files and original row order; not numeric wall-clock timestamps",
              "upstream_files": selected, "metadata_file": metadata_row, "counts": totals, "weeks": weeks,
              "events_sha256": sha(output), "preparer_sha256": sha(__file__)}
    write_json(output.with_suffix(".source.json"), source)
    return source


def prepare_arrays(frame: pd.DataFrame, output: Path, variant: str, dataset: str, source: dict):
    raw_users, users = np.unique(frame.user.to_numpy(), return_inverse=True)
    raw_items, items = np.unique(frame.item.to_numpy(), return_inverse=True)
    timestamps = frame.time.to_numpy(dtype=np.int64)
    users, items = users.astype(np.int32), items.astype(np.int32)
    order = np.lexsort((timestamps, users))
    users, items, timestamps = users[order], items[order], timestamps[order]
    del order
    source = {**source, "condition": variant, "preparer_sha256": sha(__file__)}
    for protocol in ("LLN", "GTS"):
        directory = output / f"{variant}_{protocol}"
        save_split(directory, users, items, timestamps, len(raw_users), len(raw_items), dataset, protocol, source)
        np.save(directory / "raw_user_ids.npy", raw_users)
        np.save(directory / "raw_item_ids.npy", raw_items)
        finish_manifest(directory)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--vk-root", type=Path, required=True)
    parser.add_argument("--kuai-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--variants", default="KuaiRec_small_gt2,KuaiRec_small_ge08,KuaiRec_big_gt2,KuaiRec_big_ge08,VK_UP_official,VK_IP_official")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    for variant in args.variants.split(","):
        if variant.startswith("KuaiRec"):
            _, size, threshold = variant.split("_")
            path = args.kuai_root / f"{size}_matrix.csv"
            frame = pd.read_csv(path, usecols=["user_id", "video_id", "timestamp", "watch_ratio"])
            raw_rows = len(frame)
            expected = 4676570 if size == "small" else 12530806
            assert raw_rows == expected
            keep = frame.watch_ratio > 2. if threshold == "gt2" else frame.watch_ratio >= .8
            positive_rows = int(keep.sum())
            missing = int((keep & frame.timestamp.isna()).sum())
            frame = frame.loc[keep & frame.timestamp.notna(), ["user_id", "video_id", "timestamp"]].copy()
            frame.columns = ["user", "item", "time"]
            frame["time"] = milliseconds(frame.time)
            source = {"path": str(path), "sha256": sha(path), "matrix": size,
                      "positive": "watch_ratio>2" if threshold == "gt2" else "watch_ratio>=0.8",
                      "raw_rows": raw_rows, "positive_rows_before_time_filter": positive_rows,
                      "excluded_missing_time": missing, "time": "original timestamp, retained at millisecond precision",
                      "article_matrix_and_threshold": "unspecified"}
            prepare_arrays(frame, args.output, variant, "KuaiRec", source)
        else:
            downloads = json.loads((args.vk_root / "verified_downloads.json").read_text())
            events = args.output.parent / "events" / f"{variant}.parquet"
            source = vk_events(args.vk_root, variant, events, downloads)
            frame = pd.read_parquet(events)
            prepare_arrays(frame, args.output, variant, variant.removesuffix("_official"), source)
        del frame
        print("DONE", variant, flush=True)


if __name__ == "__main__":
    main()
