"""Persistently wait for both queues, then verify and render the complete batch."""
import json
import argparse
import os
from pathlib import Path
import subprocess
import sys
import time
import shutil

ROOT = Path(__file__).resolve().parents[2]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--resume', action='store_true')
    args = parser.parse_args()
    out = ROOT / "outputs/reporting"
    out.mkdir(parents=True, exist_ok=args.resume)
    history = ROOT / 'outputs/failed_attempts' / ('reporting_resume_' + str(time.time_ns()))
    if args.resume:
        history.mkdir(parents=True)
        if (out/'exit_code').exists():
            shutil.move(str(out/'exit_code'), str(history/'exit_code'))
    env = os.environ.copy()
    env.update(PYTHONPATH=str(ROOT / "src"), OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1")
    code = 1
    try:
        for queue in ("training", "evaluation"):
            marker = ROOT / "outputs" / queue / "exit_code"
            while not marker.exists():
                time.sleep(10)
            assert marker.read_text().strip() == "0", queue
        for name, args in (
                ("audit", []),
                ("summarize", ["--input", "outputs", "--output", "research/remaining_benchmarks"]),
                ("render", ["--report", "research/remaining_benchmarks"])):
            record_path = out / (name + '.exit.json')
            if record_path.exists():
                previous = json.loads(record_path.read_text())
                if previous['exit_code'] == 0:
                    print(name, 'reused completed verification', flush=True)
                    continue
                for path in (record_path, out/(name+'.log')):
                    if path.exists():shutil.move(str(path), str(history/path.name))
            start = time.monotonic()
            with (out / (name + ".log")).open("w") as log:
                rc = subprocess.call([sys.executable, str(Path(__file__).with_name(name + ".py")), *args],
                                     cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT)
            record = dict(job=name, exit_code=rc, elapsed_s=time.monotonic()-start)
            (out / (name + ".exit.json")).write_text(json.dumps(record, indent=2) + "\n")
            print(record, flush=True)
            assert rc == 0, name
        code = 0
    finally:
        (out / "exit_code").write_text(str(code) + "\n")
    raise SystemExit(code)


if __name__ == "__main__":
    main()
