"""One GPU worker; fixed small-domain grid followed by large-domain learning curves."""
import json
import os
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "experiments/archive_comparison"))
from common import write_json, sha


def main():
    out = ROOT / "outputs/training_20261217"
    out.mkdir(parents=True, exist_ok=False)
    primary = [(d, p) for d in ("ML-1M", "KuaiRec") for p in ("LLN", "GTS")]
    jobs = [(d, p, 0) for d, p in primary]
    jobs += [(d, p, profile) for d, p in primary for profile in range(1, 9 if d == "ML-1M" else 8)]
    jobs += [(d, p, 0) for d in ("YAMBDA", "VK_UP", "VK_IP") for p in ("LLN", "GTS")]
    assert len(jobs) == 40
    write_json(out / "registered_grid.json", {"jobs": jobs, "seed": 0, "epochs": 80,
        "sources": {p.name: sha(p) for p in Path(__file__).parent.glob("*.py")},
        "protocol_sha256": sha(ROOT / "research/planning_gain/PROTOCOL.md")})
    environment = os.environ.copy()
    environment.update(OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", PYTHONPATH=str(ROOT / "src"))
    records = []
    for dataset, protocol, profile in jobs:
        name = f"{dataset}_{protocol}_profile{profile}"
        command = [sys.executable, str(Path(__file__).with_name("train.py")), "--dataset", dataset,
            "--protocol", protocol, "--profile", str(profile), "--output", str(out / name)]
        print("START", name, flush=True)
        start = time.monotonic()
        with (out / f"{name}.log").open("w") as log:
            code = subprocess.call(command, stdout=log, stderr=subprocess.STDOUT, env=environment)
        record = {"job": name, "dataset": dataset, "protocol": protocol, "profile": profile,
                  "exit_code": code, "elapsed_s": time.monotonic() - start}
        write_json(out / f"{name}.exit.json", record)
        records.append(record)
        print("END", record, flush=True)
    write_json(out / "queue.json", records)
    code = int(any(r["exit_code"] for r in records))
    (out / "exit_code").write_text(f"{code}\n")
    raise SystemExit(code)


if __name__ == "__main__":
    main()
