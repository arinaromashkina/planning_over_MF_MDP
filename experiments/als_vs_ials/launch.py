"""Persistent bounded evaluation; validation completes before each test series."""
from concurrent.futures import ThreadPoolExecutor, as_completed
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import time
from shared import ROOT, CONDITIONS, sources, sha, write_json


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    out = ROOT/"outputs/evaluation"
    out.mkdir(parents=True, exist_ok=args.resume)
    registry = dict(conditions=CONDITIONS, seeds=[0, 1, 2], sources=sources(),
                    protocol_sha256=sha(ROOT/"research/als_vs_ials/PROTOCOL.md"),
                    workers=args.workers)
    if args.resume:
        assert json.loads((out/"registry.json").read_text()) == json.loads(json.dumps(registry))
    else:
        write_json(out/"registry.json", registry)
    assert (ROOT/"outputs/prepare.exit").read_text().strip() == "0"
    env = os.environ.copy()
    env.update(PYTHONPATH=str(ROOT/"src"), OPENBLAS_NUM_THREADS="1",
               OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")

    def run(name, arguments):
        record = out/(name+".exit.json")
        if record.exists():
            assert json.loads(record.read_text())["exit_code"] == 0
            for filename, digest in json.loads((out/name/"manifest.json").read_text()).items():
                assert sha(out/name/filename) == digest
            return
        started = time.monotonic()
        with (out/(name+".log")).open("w") as log:
            command = [sys.executable, str(Path(__file__).with_name("run.py")),
                       "--output", str(out/name), *map(str, arguments)]
            code = subprocess.call(command, env=env, stdout=log, stderr=subprocess.STDOUT)
        write_json(record, dict(job=name, exit_code=code, elapsed_s=time.monotonic()-started))
        print(name, code, flush=True)
        assert code == 0, name

    def condition(name):
        valid = name+"_valid_seed0"
        run(valid, ["--condition", name, "--seed", 0])
        for seed in range(3):
            run(f"{name}_test_seed{seed}",
                ["--condition", name, "--seed", seed, "--selection", out/valid])
    code = 1
    try:
        with ThreadPoolExecutor(max_workers=args.workers) as executor:
            for future in as_completed([executor.submit(condition, n) for n in CONDITIONS]):
                future.result()
        code = 0
    finally:
        (out/"exit_code").write_text(str(code)+"\n")
    raise SystemExit(code)


if __name__ == "__main__":
    main()
