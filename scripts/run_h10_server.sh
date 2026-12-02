#!/usr/bin/env bash
# Launch inside tmux after tests and a short end-to-end run pass.
set -euo pipefail
cd "$(dirname "$0")/.."
run_id="${1:?Supply a unique run ID}"
shift
[[ "$run_id" =~ ^[A-Za-z0-9_-]+$ ]] || { echo "Invalid run ID" >&2; exit 2; }
run_root="outputs/h10/$run_id"
mkdir -p outputs/h10
mkdir "$run_root"
trap 'printf "%s\n" "$?" > "$run_root/exit_code"' EXIT
printf '%s\n' "$$" > "$run_root/launcher.pid"
date -u +%Y-%m-%dT%H:%M:%SZ > "$run_root/started_utc.txt"
cp docs/H10_BUDGET_ADAPTIVE_MCTS.md "$run_root/PROTOCOL.md"
export PYTHONPATH="$PWD/src:$PWD"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
.venv/bin/python -u experiments/h10/run_budget_scheduler.py \
  --output "$run_root/experiment" "$@"
