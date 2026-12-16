#!/usr/bin/env bash
set -euo pipefail
ssh -o BatchMode=yes -o ConnectTimeout=15 root@176.53.248.106 'python3 -' <<'PY'
from pathlib import Path
import json
from datetime import datetime, timezone

batch = Path('/root/work/mf-mdp-study-v1/outputs/study/stage2_20261216')
state = json.loads((batch/'status.json').read_text())
print('Checked UTC:', datetime.now(timezone.utc).isoformat())
print('Queue:', state['stage'], f"{state['completed']}/{state['total']} verified")
print('Heartbeat UTC:', datetime.fromtimestamp(state['updated_at'], timezone.utc).isoformat())
current = state.get('current')
if current:
    print('Current:', current)
    p = batch/current/'status.json'
    if p.exists(): print(json.dumps(json.loads(p.read_text()), indent=2))
for run, result in state['results'].items():
    if result['stage'] != 'verified': print('Attention:', run, result)
print('Live report:', batch/'report/findings.md')
PY
