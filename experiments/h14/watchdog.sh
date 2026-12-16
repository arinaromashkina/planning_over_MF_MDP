#!/usr/bin/env bash
# H14 server watchdog: relaunch grids if not running. Idempotent (skip-existing
# JSONs + non-blocking flock inside run_grid.py). Safe under reboots and session
# reaping — no tmux dependency.
set -u
cd "$HOME/work/mf-mdp-h14"
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2

if ! pgrep -f "run_grid.py.*mf_recency" >/dev/null; then
  setsid nohup .venv/bin/python -u experiments/h14/run_grid.py \
    --configs configs/h14/env_f_flagship.yaml --tag flagship \
    --arms main strong stationary --reps mf mf_recency mf_fatigue \
    --with-oracle --with-plank --with-controls --max-parallel 2 --lock main \
    >> logs_h14_watchdog.txt 2>&1 < /dev/null &
fi

if ! pgrep -f "run_grid.py.*gru_only" >/dev/null; then
  setsid nohup .venv/bin/python -u experiments/h14/run_grid.py \
    --configs configs/h14/env_f_flagship.yaml --tag flagship \
    --arms main --reps mf_gru gru_only --policies greedy plan1 planK \
    --with-plank --max-parallel 1 --lock gru \
    >> logs_h14_gru_watchdog.txt 2>&1 < /dev/null &
fi
