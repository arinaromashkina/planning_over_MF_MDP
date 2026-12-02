#!/usr/bin/env bash
# Run inside a persistent tmux session after preflight tests pass.
# Usage: bash scripts/run_h9_server.sh RUN_ID [ablation CLI options]
set -euo pipefail
cd "$(dirname "$0")/.."
run_id="${1:?Supply a unique run ID}"; shift
[[ "$run_id" =~ ^[A-Za-z0-9_-]+$ ]] || { echo "Invalid run ID" >&2; exit 2; }
run_root="outputs/h9/$run_id"
mkdir -p outputs/h9
mkdir "$run_root"
trap 'printf "%s\n" "$?" > "$run_root/exit_code"' EXIT
printf '%s\n' "$$" > "$run_root/launcher.pid"
date -u +%Y-%m-%dT%H:%M:%SZ > "$run_root/started_utc.txt"
export PYTHONPATH="$PWD/src"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
.venv/bin/python -u experiments/h9/audit_transition_semantics.py \
  --output "$run_root/transition_audit.json"
.venv/bin/python -u experiments/h9/run_self_loop_ablation.py \
  --output "$run_root/ablation" "$@"
