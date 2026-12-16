"""Run matched tree diagnostics as the corresponding factor jobs complete."""
from concurrent.futures import ThreadPoolExecutor, as_completed
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import time

from verify import verify


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--base", required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--limit-users", type=int, default=256)
    args = p.parse_args()
    base, out = Path(args.base), Path(args.output)
    out.mkdir(parents=True, exist_ok=False)
    jobs = [f"{profile}_{protocol}_seed{seed}" for profile in ("legacy", "archive")
            for protocol in ("lln5", "gts") for seed in range(3)]
    child_env = os.environ.copy()
    for key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
        child_env[key] = "1"

    def run(name):
        exit_file = base / f"{name}.exit.json"
        deadline = time.monotonic() + 7200
        while not exit_file.exists():
            if time.monotonic() > deadline:
                raise TimeoutError(name)
            time.sleep(3)
        assert json.loads(exit_file.read_text())["exit_code"] == 0, name
        verify(base / name)
        cmd = [sys.executable, str(Path(__file__).with_name("tree.py")), "--base", str(base / name),
               "--output", str(out / name), "--limit-users", str(args.limit_users)]
        started = time.monotonic()
        print(f"START {name}", flush=True)
        with (out / f"{name}.log").open("w") as log:
            code = subprocess.call(cmd, stdout=log, stderr=subprocess.STDOUT, env=child_env)
        if code == 0:
            verify(out / name)
        record = {"name": name, "exit_code": code, "elapsed_s": time.monotonic() - started}
        (out / f"{name}.exit.json").write_text(json.dumps(record) + "\n")
        print(f"END {record}", flush=True)
        return record

    results = []
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        for future in as_completed([pool.submit(run, name) for name in jobs]):
            try:
                results.append(future.result())
            except Exception as exc:
                results.append({"exit_code": 1, "error": str(exc)})
    (out / "queue.json").write_text(json.dumps(results, indent=2) + "\n")
    code = int(any(r["exit_code"] for r in results))
    (out / "exit_code").write_text(str(code) + "\n")
    raise SystemExit(code)


if __name__ == "__main__":
    main()
