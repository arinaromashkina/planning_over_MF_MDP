#!/usr/bin/env bash
# Build the manuscript using bundled figures; no data or experiment run is needed.
set -euo pipefail
paper_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
cd "$paper_dir"
if command -v tectonic >/dev/null 2>&1; then
    tectonic --keep-logs --keep-intermediates article.tex
elif command -v latexmk >/dev/null 2>&1; then
    latexmk -xelatex -interaction=nonstopmode -halt-on-error article.tex
else
    echo "Install Tectonic or a TeX distribution providing latexmk and XeLaTeX." >&2
    exit 1
fi
