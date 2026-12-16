#!/usr/bin/env bash
# Run inside an isolated server checkout. Never overwrite an existing run root.
set -euo pipefail
cd /root/work/mf-mdp-study-v1
export PYTHONPATH="$PWD/deps:$PWD/src"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
PY=/root/work/mf-mdp-h14/.venv/bin/python
RUN="outputs/study/pilot_$(date -u +%Y%m%dT%H%M%SZ)"
mkdir -p "$RUN"
printf '%s\n' "$RUN" > outputs/study/latest_pilot.txt
trap 'printf "%s\n" "$?" > "$RUN/exit_code"' EXIT
"$PY" -m pytest -q tests/test_study_ials.py > "$RUN/tests.log" 2>&1
for protocol in LLN GTS; do
  "$PY" experiments/study/run_confidence.py \
    --data /root/work/mf-mdp-h3/data/ml-1m/ratings.dat --dataset ML-1M \
    --protocol "$protocol" --seed 17 --max-roots 1000 --out "$RUN/ML-1M_${protocol}_17" \
    > "$RUN/ML-1M_${protocol}_17.log" 2>&1
  "$PY" experiments/study/verify_confidence.py "$RUN/ML-1M_${protocol}_17"
  "$PY" experiments/study/run_confidence.py \
    --data /root/work/mf-mdp-h6/data/KuaiRec/data/small_matrix.csv --dataset KuaiRec \
    --protocol "$protocol" --seed 17 --max-roots 1000 --out "$RUN/KuaiRec_${protocol}_17" \
    > "$RUN/KuaiRec_${protocol}_17.log" 2>&1
  "$PY" experiments/study/verify_confidence.py "$RUN/KuaiRec_${protocol}_17"
done
