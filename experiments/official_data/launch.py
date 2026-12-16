"""Run the frozen official-data grid with checked subprocess completion."""
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
import os
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "experiments/archive_comparison"))
from common import sha, write_json
from verify import verify

VARIANTS = ("KuaiRec_small_gt2", "KuaiRec_small_ge08", "KuaiRec_big_gt2",
            "KuaiRec_big_ge08", "VK_UP_official", "VK_IP_official")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--prepared", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=3)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    jobs = [(variant, protocol, seed) for variant in VARIANTS for protocol in ("LLN", "GTS") for seed in range(3)]
    for variant, protocol, _ in jobs:
        assert (args.prepared / f"{variant}_{protocol}/manifest.json").exists()
    write_json(args.output / "registered_grid.json", {"jobs": jobs, "workers": args.workers,
        "sources": {str(p.relative_to(ROOT)): sha(p) for p in Path(__file__).parent.glob("*.py")},
        "factor_settings": {"factors": 48, "alpha": 40, "reg": .1, "iterations": 10},
        "cohort": {"valid": 50, "test": 150, "seed": 20261216},
        "primary_kuai_condition": "small_gt2; selected from source documentation before results",
        "rule": "No dataset variant chosen by distance to published test values"})
    environment = os.environ.copy()
    environment.update(OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", PYTHONPATH=str(ROOT / "src"))

    def run(job):
        variant, protocol, seed = job
        name = f"{variant}_{protocol}_seed{seed}"
        out = args.output / name
        command = [sys.executable, str(ROOT / "experiments/archive_comparison/matched.py"),
                   "--archive", str(ROOT / "vendor_archive"), "--prepared", str(args.prepared / f"{variant}_{protocol}"),
                   "--seed", str(seed), "--output", str(out)]
        start = time.monotonic()
        print("START", name, flush=True)
        with (args.output / f"{name}.log").open("w") as log:
            code = subprocess.call(command, stdout=log, stderr=subprocess.STDOUT, env=environment)
        result = {"job": name, "condition": variant, "protocol": protocol, "seed": seed,
                  "exit_code": code, "elapsed_s": time.monotonic() - start}
        if code == 0:
            try:
                result["verification"] = verify(out)
            except Exception as exc:
                result.update(exit_code=1, verification_error=str(exc))
        write_json(args.output / f"{name}.exit.json", result)
        print("END", result, flush=True)
        return result

    with ThreadPoolExecutor(max_workers=args.workers) as executor:
        results = [f.result() for f in as_completed([executor.submit(run, job) for job in jobs])]
    write_json(args.output / "queue.json", results)
    code = int(any(r["exit_code"] for r in results))
    (args.output / "exit_code").write_text(f"{code}\n")
    raise SystemExit(code)


if __name__ == "__main__":
    main()
