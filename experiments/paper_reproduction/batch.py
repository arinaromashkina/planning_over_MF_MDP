"""Bounded local/remote queue; every child exit is recorded and checked."""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
import os
from pathlib import Path
import subprocess
import sys
import time


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--ratings", required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--workers", type=int, default=3)
    args = p.parse_args()
    root = Path(args.output)
    root.mkdir(parents=True, exist_ok=False)
    jobs = [(profile, protocol, n, seed) for profile in ("legacy", "archive")
            for protocol, n in (("lln", 1), ("lln", 5), ("gts", 5)) for seed in range(3)]
    child_env = os.environ.copy()
    for key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
        child_env[key] = "1"

    def run(job):
        profile, protocol, n, seed = job
        name = f"{profile}_{protocol}{n if protocol == 'lln' else ''}_seed{seed}"
        cmd = [sys.executable, str(Path(__file__).with_name("run.py")), "--ratings", args.ratings,
               "--output", str(root / name), "--profile", profile, "--protocol", protocol,
               "--n", str(n), "--seed", str(seed)]
        started = time.time()
        print(f"START {name}", flush=True)
        with (root / f"{name}.log").open("w") as log:
            code = subprocess.call(cmd, stdout=log, stderr=subprocess.STDOUT, env=child_env)
        record = {"name": name, "exit_code": code, "elapsed_s": time.time() - started}
        (root / f"{name}.exit.json").write_text(json.dumps(record) + "\n")
        print(f"END {record}", flush=True)
        return record

    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        results = [f.result() for f in as_completed([pool.submit(run, job) for job in jobs])]
    (root / "queue.json").write_text(json.dumps(results, indent=2) + "\n")
    code = int(any(r["exit_code"] for r in results))
    (root / "exit_code").write_text(str(code) + "\n")
    raise SystemExit(code)


if __name__ == "__main__":
    main()
