# Article replication diagnostics

Start with [the readable result tables (Russian)](findings_ru.md),
then [the frozen protocol and source audit](PROTOCOL.md).
The target is arXiv:2607.02115v2 Tables 1–2. The supplied archive is a different
implementation; its relationship to the paper is not established.

## Completed batch

2026-12-16: 18 MovieLens-1M baseline/Plan-1 jobs + 12 matched tree jobs, all exit 0.
Baseline: two factor profiles x LLN1/LLN5/GTS x seeds 0/1/2.
Each includes the article and archive history state conventions.
Tree: both profiles x LLN5/GTS x seeds 0/1/2; the same 256 users per protocol,
128 simulations, width 20, horizon 10. No GRPO in these runs.

Independent verification: 2,512,608 ranking/metric rows, all output manifests.
All 272 aggregate conditions have three seeds. Local suite: 143 passed, 2 skipped
(optional dependencies). 200 article table numbers checked against arXiv TeX.
These are exploratory diagnostics, not exact replication or Wilcoxon claims.

- [aggregate.csv](aggregate.csv): every condition, including both 150-user controls.
- [per_seed.csv](per_seed.csv): per-seed aggregates.
- [contrasts.csv](contrasts.csv): paired user bootstrap after averaging seeds.
- [sources.json](sources.json): input/config/source provenance and verification.
- [DATA_STATUS.md](DATA_STATUS.md): available sources for the other four benchmarks.

## Reproduce / inspect

Compute directory: `/root/work/mf-mdp-paper-reproduction`.
Baseline outputs: `outputs/ml1m_batch_20261216`.
Tree outputs: `outputs/ml1m_tree_20261216`.
Raw rankings, factors and manifests stay on the compute server. Configurations,
metrics, verification and tree diagnostics are also locally cached under
`outputs/author_reproduction/`. Original archive/PDF/source inspection is there.
The 156.9 MB user archive contains data and is intentionally excluded from Git.

```bash
bash scripts/check_paper_reproduction.sh

# Use new output directory names; runners refuse to overwrite a run.
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python experiments/paper_reproduction/batch.py \
  --ratings /path/to/ml-1m/ratings.dat --output outputs/new_baseline --workers 3
python experiments/paper_reproduction/tree_batch.py \
  --base outputs/new_baseline --output outputs/new_tree --workers 2 --limit-users 256
python experiments/paper_reproduction/summarize.py \
  --baseline outputs/new_baseline --tree outputs/new_tree --output outputs/new_summary
python experiments/paper_reproduction/build_report.py --summary outputs/new_summary

# Rebuild the readable tables from the checked-in aggregate CSVs (no raw data needed).
python experiments/paper_reproduction/build_report.py --summary research/reproduction
```

NumPy is the only third-party runtime dependency. Development Python 3.11;
server Python 3.14.4. Legacy metrics/planners and existing study outputs remain
historical; this batch uses the isolated `mf_mdp.reproduction` module and full
Recall denominator. The old reproduction note's misleading Static label was
corrected; its original measurements were not replaced.

Exact matching still needs the actual LLN n, GTS cutoffs, evaluation cohorts,
factor parameters, selected search settings and leaf definition. They are
absent from both the article PDF and its public source. Larger tree budgets
and the other benchmark rows have not been evaluated in this batch.
