# Benchmark report

The Russian manuscript presents the completed iALS study as a paper-style
research report, with plain-language hypotheses and benchmark comparison tables.
It is separate from the historical manuscript under `paper/`.

- [PDF](benchmark_report_ru.pdf): 9 pages and 18 tables.
- [Readable Markdown](benchmark_report_ru.md): the complete generated document.
- [LaTeX](benchmark_report_ru.tex): the complete generated typesetting source.
- [Editable manuscript](manuscript_ru.md): narrative and table insertion markers.
- [Table values](tables.json) and [input hashes](sources.json).

Edit `manuscript_ru.md` for prose and `preamble.tex` for layout. Numeric tables
come from the verified stage-one and stage-two artifacts via
`experiments/study/build_benchmark_report.py`. `±` means sample SD of three seed
means; paired confidence intervals are presented separately. Ranking metrics
are multiplied by 100. All evaluations are validation-only.

The clarity revision separates measured baselines from extensions in the tables.
Confidence comparisons include popularity within the shared personalized pool,
iALS-dot, and iALS-cosine. Table 9 explains each response model's inputs and what
is trained; table 11 explains how the user profile changes after an outcome.
The narrative is 42% shorter than the first version, with formulas and training
details in the appendix. The revised conclusions acknowledge that iALS-dot has
the highest GTS Recall on ML-1M and KuaiRec in the confidence comparison.

Tables 15/16 also compare GRPO directly with one-step selection and MCTS on the
exact saved policy cohorts: 481 ML-1M users and 1,000 KuaiRec users. These rows
come from `research/report/tree_grpo/`, not the earlier 256-user planning pilot.
The fixed tree is evaluated once; its zero SD does not represent three fits.
See `research/TREE_GRPO_COMPARISON.md` for the protocol and verification.

Build from the project root:

```bash
bash research/paper/build.sh
```

Generation uses Python's standard library. PDF compilation uses Tectonic and
the system Times New Roman, Arial, and Courier New fonts. The current PDF embeds
the fonts. Large data/checkpoints are unnecessary, but the stage-two per-run
`summary.csv` files and the first-series split manifests must be available under
`outputs/study/`, in addition to the report CSV files.

The completed document was rendered and visually inspected. A separate check
recomputed all 300 first-series aggregate rows from the 30 per-run summaries,
verified source hashes, and checked PDF table count, missing glyphs, and clipping.
The revised audit also checked all 60 baseline metric cells against their CSV
sources, all 8 added tree/one-step cells, and 634 printed decimal tokens within
their respective PDF table sections. The matched runs independently recomputed
5,924 metric rows; all 24 paired contrast means were also checked locally.
Diagnostic renders and verification metadata are under the git-ignored
`outputs/study/document_checks/tree_comparison/` directory; the current audit is
also saved as `outputs/study/document_checks/verification.json`.
