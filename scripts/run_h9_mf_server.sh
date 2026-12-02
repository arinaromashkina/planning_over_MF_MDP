#!/usr/bin/env bash
# Usage: bash scripts/run_h9_mf_server.sh UNIQUE_RUN_ID [runner options]
set -euo pipefail
cd "$(dirname "$0")/.."
run_id="${1:?Supply a unique run ID}"; shift
[[ "$run_id" =~ ^[A-Za-z0-9_-]+$ ]] || { echo "Invalid run ID" >&2; exit 2; }
run_root="outputs/h9_mf/$run_id"
mkdir -p outputs/h9_mf
mkdir "$run_root"
trap 'printf "%s\n" "$?" > "$run_root/exit_code"' EXIT
printf '%s\n' "$$" > "$run_root/launcher.pid"
date -u +%Y-%m-%dT%H:%M:%SZ > "$run_root/started_utc.txt"
cp docs/H9_MF_EXECUTION.md "$run_root/PROTOCOL.md"
export PYTHONPATH="$PWD/src"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
.venv/bin/python -u experiments/h9/run_mf_ablation.py --output "$run_root/ablation" "$@"
