"""Repair the known final-status ordering defect, preserving the original manifest.

This command refuses to repair any changed model, prediction, ranking or metric.
It requires the sole mismatch to be status.json and requires a completed status.
"""
from __future__ import annotations
import argparse
from pathlib import Path
import json
from common import sha, write_json


def repair(out: Path):
    path=out/"manifest.json";manifest=json.loads(path.read_text())
    differences=[r["path"] for r in manifest["outputs"] if sha(out/r["path"])!=r["sha256"]]
    if not differences:return {"status":"no_repair_needed"}
    if differences!=["status.json"] or json.loads((out/"status.json").read_text()).get("stage")!="completed":
        raise ValueError(f"Not the known status-only metadata defect: {differences}")
    original_hash=sha(path);backup=out/"manifest.before_status_fix.json"
    with backup.open("xb") as stream:stream.write(path.read_bytes())
    for row in manifest["outputs"]:
        if row["path"]=="status.json":
            row["sha256"]=sha(out/"status.json");row["bytes"]=(out/"status.json").stat().st_size
    manifest["outputs"].append({"path":backup.name,"sha256":sha(backup),"bytes":backup.stat().st_size})
    manifest["metadata_repair"]={"original_manifest_sha256":original_hash,
        "reason":"Final status was written after output hashing; every scientific artifact matched its original hash",
        "changed_output":"status.json","repair_code_sha256":sha(__file__)}
    write_json(path,manifest)
    return manifest["metadata_repair"]


if __name__=="__main__":
    parser=argparse.ArgumentParser();parser.add_argument("runs",nargs="+");args=parser.parse_args()
    for run in args.runs:print(run,repair(Path(run)))
