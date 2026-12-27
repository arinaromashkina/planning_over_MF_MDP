"""Produce verified reports after both persistent queues have completed."""
import json
import os
from pathlib import Path
import subprocess
import sys
import time
from shared import ROOT, write_json


def main():
    env = os.environ.copy()
    env.update(PYTHONPATH=str(ROOT/"src"), OPENBLAS_NUM_THREADS="1",
               OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")
    while True:
        marker = ROOT/"outputs/evaluation/exit_code"
        audit = ROOT/"outputs/audit/status.json"
        if marker.exists():
            assert marker.read_text().strip() == "0"
            if audit.exists() and json.loads(audit.read_text())["completed"] == 40:
                break
        time.sleep(10)
    for name in ("provenance", "summarize", "render"):
        command = [sys.executable, str(Path(__file__).with_name(name+".py"))]
        if name == "render":
            command += ["--report", str(ROOT/"research/als_vs_ials")]
        started = time.monotonic()
        code = subprocess.call(command, env=env)
        write_json(ROOT/"outputs"/(name+".exit.json"),
                   dict(exit_code=code, elapsed_s=time.monotonic()-started))
        assert code == 0, name
    (ROOT/"outputs/report.exit").write_text("0\n")


if __name__ == "__main__":
    main()
