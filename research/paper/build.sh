#!/usr/bin/env bash
set -euo pipefail
report_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
project_root="$(cd -- "$report_dir/../.." && pwd)"
python3 "$project_root/experiments/study/build_benchmark_report.py"
cd "$report_dir"
tectonic --keep-logs benchmark_report_ru.tex
