#!/usr/bin/env bash
set -euo pipefail
ssh -o BatchMode=yes -o ConnectTimeout=15 root@176.53.248.106 \
  '/root/work/mf-mdp/.venv/bin/python -' <<'PY'
from pathlib import Path
import json

root = Path('/root/work/mf-mdp-paper-reproduction/outputs')
for name, expected in [('ml1m_batch_20261216', 18), ('ml1m_tree_20261216', 12)]:
    batch = root / name
    completed = [json.loads(p.read_text()) for p in batch.glob('*.exit.json')]
    good = sum(r['exit_code'] == 0 for r in completed)
    bad = len(completed) - good
    print(f'{name}: completed={good}/{expected}, failed={bad}')
    for path in sorted(batch.glob('*/status.json')):
        status = json.loads(path.read_text())
        if status['stage'] != 'completed':
            print(' ', path.parent.name, status)
    if (batch / 'exit_code').exists():
        print(' queue exit:', (batch / 'exit_code').read_text().strip())
PY
