"""Finalize only after the registered queues succeed; keep auditable exit records."""
from pathlib import Path
import json
import os
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[2]


def main():
    out = ROOT / 'outputs/reporting_20261217'
    out.mkdir(parents=True, exist_ok=False)
    environment = os.environ.copy()
    environment.update(PYTHONPATH=str(ROOT / 'src'), OPENBLAS_NUM_THREADS='1', OMP_NUM_THREADS='1', MKL_NUM_THREADS='1')
    exit_code = 1
    try:
        for folder in ('training_20261217', 'planning_20261217'):
            path = ROOT / 'outputs' / folder / 'exit_code'
            while not path.exists():
                time.sleep(15)
            assert path.read_text().strip() == '0', folder
        for name, args in (
            ('reference', []), ('audit', []),
            ('summarize', ['--input', 'outputs', '--output', 'research/planning_gain']),
            ('render', ['--report', 'research/planning_gain']),
        ):
            started = time.monotonic()
            with (out / f'{name}.log').open('w') as log:
                code = subprocess.call([sys.executable, str(Path(__file__).with_name(name+'.py')), *args],
                    cwd=ROOT, env=environment, stdout=log, stderr=subprocess.STDOUT)
            record = {'job': name, 'exit_code': code, 'elapsed_s': time.monotonic()-started}
            (out / f'{name}.exit.json').write_text(json.dumps(record, indent=2)+'\n')
            print(record, flush=True)
            assert code == 0, name
        exit_code = 0
    finally:
        (out / 'exit_code').write_text(f'{exit_code}\n')
    raise SystemExit(exit_code)


if __name__ == '__main__':
    main()
