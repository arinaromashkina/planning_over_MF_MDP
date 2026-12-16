"""Bounded repeat-policy diagnostic, using immutable factors from the prior series."""
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
import os
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "experiments/archive_comparison"))
from common import write_json
from verify import verify


def main():
    base = Path("/root/work/mf-mdp-archive-v-paper")
    output = ROOT / "outputs/repeats_20261216"
    output.mkdir(parents=True, exist_ok=False)
    environment = os.environ.copy()
    environment.update(OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", PYTHONPATH=str(ROOT / "src"))

    def run(job):
        protocol, seed = job
        name = f"YAMBDA_{protocol}_seed{seed}"
        command = [sys.executable, str(Path(__file__).with_name("repeats.py")),
                   "--reference", str(base / "outputs/matched_20261216" / name),
                   "--prepared", str(base / f"data/common_v1/YAMBDA_{protocol}"),
                   "--output", str(output / name)]
        start = time.monotonic()
        with (output / f"{name}.log").open("w") as log:
            code = subprocess.call(command, stdout=log, stderr=subprocess.STDOUT, env=environment)
        result = {"job": name, "exit_code": code, "elapsed_s": time.monotonic() - start}
        if code == 0:
            try:
                result["verification"] = verify(output / name)
            except Exception as exc:
                result.update(exit_code=1, verification_error=str(exc))
        write_json(output / f"{name}.exit.json", result)
        print(result, flush=True)
        return result

    with ThreadPoolExecutor(max_workers=2) as executor:
        results = [f.result() for f in as_completed([executor.submit(run, (protocol, seed))
                   for protocol in ("LLN", "GTS") for seed in range(3)])]
    write_json(output / "queue.json", results)
    code = int(any(r["exit_code"] for r in results))
    (output / "exit_code").write_text(f"{code}\n")
    raise SystemExit(code)


if __name__ == "__main__":
    main()
