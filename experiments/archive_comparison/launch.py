"""Launch bounded subprocesses with checked completion and per-job exit records."""
from concurrent.futures import ThreadPoolExecutor, as_completed
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import time

from common import write_json
from verify import verify


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--mode", choices=["native", "matched"], required=True)
    p.add_argument("--archive", required=True)
    p.add_argument("--prepared")
    p.add_argument("--output", required=True)
    p.add_argument("--workers", type=int, default=2)
    args = p.parse_args()
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=False)
    if args.mode == "native":
        jobs = [("ML-100k", None, 0)] + [(dataset, None, seed) for dataset in
                ("ML-1M", "KuaiRec", "YAMBDA-likes", "VK-archive") for seed in range(3)]
    else:
        if not args.prepared:
            p.error("--prepared required for matched comparisons")
        jobs = [(dataset, protocol, seed) for dataset in ("ML-1M", "KuaiRec", "VK_IP", "VK_UP", "YAMBDA")
                for protocol in ("LLN", "GTS") for seed in range(3)]
    child_env = os.environ.copy()
    for key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
        child_env[key] = "1"

    def run(job):
        dataset, protocol, seed = job
        name = f"{dataset}_{protocol + '_' if protocol else ''}seed{seed}"
        command = [sys.executable, str(Path(__file__).with_name(f"{args.mode}.py")),
                   "--archive", args.archive, "--seed", str(seed), "--output", str(out / name)]
        if args.mode == "native":
            command += ["--dataset", dataset]
        else:
            command += ["--prepared", str(Path(args.prepared) / f"{dataset}_{protocol}")]
        started = time.monotonic()
        print(f"START {name}", flush=True)
        with (out / f"{name}.log").open("w") as log:
            code = subprocess.call(command, stdout=log, stderr=subprocess.STDOUT, env=child_env)
        record = {"job": name, "exit_code": code, "elapsed_s": time.monotonic() - started}
        if code == 0:
            try:
                record["verification"] = verify(out / name)
            except Exception as exc:
                record.update(exit_code=1, verification_error=str(exc))
        write_json(out / f"{name}.exit.json", record)
        print(f"END {record}", flush=True)
        return record

    results = []
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        for future in as_completed([pool.submit(run, job) for job in jobs]):
            results.append(future.result())
    write_json(out / "queue.json", results)
    code = int(any(r["exit_code"] for r in results))
    (out / "exit_code").write_text(f"{code}\n")
    raise SystemExit(code)


if __name__ == "__main__":
    main()
