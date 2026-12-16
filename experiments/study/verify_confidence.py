"""Independent evaluation from saved targets and rankings; no metric imports."""
from __future__ import annotations
import argparse
from pathlib import Path
import json
import math
import pandas as pd
from common import sha, write_json


def verify(path: Path) -> dict:
    manifest = json.loads((path / "manifest.json").read_text())
    if manifest["status"] != "completed":
        raise ValueError("Run has not completed")
    for artifact in manifest["outputs"]:
        assert sha(path / artifact["path"]) == artifact["sha256"], artifact["path"]
    targets = pd.read_parquet(path / "targets.parquet").groupby("root_id").item_key.apply(set).to_dict()
    pools = pd.read_parquet(path / "candidates.parquet").groupby("root_id").item_key.apply(set).to_dict()
    rankings = pd.read_parquet(path / "rankings.parquet")
    reported = pd.read_parquet(path / "metrics.parquet")
    groups = {key: frame for key, frame in rankings.groupby(["root_id", "method_id"])}
    errors = []
    for row in reported.itertuples():
        frame = groups.get((row.root_id, row.method_id))
        ids = [] if frame is None else frame.sort_values("rank").item_key.tolist()
        assert len(ids) == len(set(ids)) and len(ids) <= 10
        if "common_root" in row.method_id:
            assert set(ids) <= pools.get(row.root_id, set())
        target = targets[row.root_id]
        recall = len(set(ids) & target) / len(target)
        dcg = sum(1 / math.log2(rank + 2) for rank, item in enumerate(ids) if item in target)
        ideal = sum(1 / math.log2(rank + 2) for rank in range(min(10, len(target))))
        errors.extend([abs(recall - row.recall), abs(dcg / ideal - row.ndcg)])
    assert max(errors, default=0) < 1e-12
    result = {"status": "passed", "metric_rows_recomputed": len(reported), "max_error": max(errors, default=0),
              "artifact_hashes_verified": len(manifest["outputs"])}
    write_json(path / "verification.json", result)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(); parser.add_argument("runs", nargs="+")
    args = parser.parse_args()
    for name in args.runs:
        print(name, verify(Path(name)))
