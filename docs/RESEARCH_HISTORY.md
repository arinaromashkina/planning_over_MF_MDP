# История исследовательских этапов

Здесь сохранена прежняя хронология проекта из README на 28 декабря 2026 года. Статусы, количества тестов и ссылки на рабочие коммиты относятся к указанным этапам, а не к текущему состоянию проекта.

Актуальные результаты и материалы защиты: [главная страница проекта](../README.md) и [финальная презентация](../final_presentation/README.md).

В частности, фраза «test evaluation remains unopened» ниже описывает ранние validation-пилоты. Последующие test-эксперименты завершены и представлены в [сравнении ALS и iALS](../research/als_vs_ials/README.md).

---

## Beyond Predictive Accuracy: Evaluating Planning over Matrix-Factorization States

**Arina Romashkina — Central University**

### YAMBDA and official VK benchmarks (December 18, 2026)

[Findings (Russian)](../research/remaining_benchmarks/findings_ru.md) ·
[Complete baseline and planner tables](../research/remaining_benchmarks/tables_ru.md) ·
[Protocol and commands](../research/remaining_benchmarks/README.md)

Completed all six dataset/protocol conditions on 2000 shared test users and three
factor seeds: 30 new fits, 6 planner validations and 18 tests. No condition establishes
a tree gain over its validation-selected static baseline. VK_IP GTS has a small
exploratory Beam nDCG gain over greedy, supported by changes for only 5 of 2000 users;
its gain over dot remains inconclusive. All 1,074,000 saved ranking rows were
independently checked. Exact article results remain unreproduced.

### Full-cohort replication and deeper search (December 17, 2026)

[Findings (Russian)](../research/planning_followup/findings_ru.md) ·
[Complete tables](../research/planning_followup/tables_ru.md) ·
[Protocol and commands](../research/planning_followup/README.md)

The fixed Plan-1 versus dot gain persists on all1377 eligible KuaiRec GTS users,
but an item-norm static control is stronger. Reward-matched deeper MCTS improves
nDCG over greedy on matched500-user tests, with unchanged Recall; norm sorting
still wins within the same candidate pool. Two predeclared rolling windows do
not establish a general temporal gain. All24new fits,30tests and6additional pool
controls completed and passed independent verification. These are exploratory
results, with negative conditions and the26-user ML-1M early window retained.

### Stronger iALS and planning gains (December 17, 2026)

[Findings (Russian)](../research/planning_gain/findings_ru.md) ·
[Full baseline and planner tables](../research/planning_gain/tables_ru.md) ·
[Learning curves](../research/planning_gain/learning_curves.pdf) ·
[Protocol and commands](../research/planning_gain/README.md)

Completed learning curves on all five datasets and validation-selected MF/planner
comparisons on ML-1M and KuaiRec. Static-dot means improve after tuning. On
KuaiRec GTS, training-consistent one-step post-dot scoring improves Recall and
nDCG over the selected dot baseline, with exploratory paired intervals above
zero. The tested tree budgets do not establish an advantage over strong static
baselines or matched greedy controls. This empirical study proceeds without
unavailable author settings; it does not claim exact article reproduction.

### Official-data reproduction continuation (December 16–17, 2026)

[Findings (Russian)](../research/official_data/findings_ru.md) ·
[Article and baseline comparison tables](../research/official_data/tables_ru.md) ·
[Protocol and commands](../research/official_data/README.md)

Complete official VK slices replace the earlier small approximations. Both
KuaiRec matrices are verified against the official release. Separate diagnostics
test YAMBDA repeat rules/time boundaries and validation-selected ML-1M factors.
Exact article reproduction remains unconfirmed; allowing music repeats differs
from the article's action space and is reported as a protocol diagnostic.

### Archive versus article-formula runs (December 16, 2026)

[Findings and benchmark tables (Russian)](../research/archive_comparison/findings_ru.md) ·
[Full tables](../research/archive_comparison/tables_ru.md) ·
[Protocol and reproduction commands](../research/archive_comparison/README.md)

Actual execution of the supplied archive, plus a matched comparison with the
article-formula implementation on ML-1M, KuaiRec, full public YAMBDA listens and
the authorized VK approximations. The matched track shares training factors,
histories, targets and users across methods; archive-native runs are reported
separately. The target remains arXiv:2607.02115v2, with unresolved author settings
explicitly distinguished from our choices. This series evaluates test sets;
the earlier validation-only study below is separate.

### Current study: exact iALS, outcomes and GRPO (December 16, 2026)

[Paper-style benchmark report (Russian PDF)](../research/paper/benchmark_report_ru.pdf) ·
[Markdown version](../research/paper/benchmark_report_ru.md)

[Interim validation report](../research/report/findings.md) ·
[230-cell registry](../research/registry.tsv) · [Reproduction commands](../research/report/reproduce.md)

[Expanded validation batch: plan and monitoring](../research/STAGE2.md) — H14 stopped;
All 18 new runs completed and passed verification on December 16, 2026.
[Expanded validation results](../research/report/stage2/findings.md).

[Direct tree/GRPO comparison](../research/TREE_GRPO_COMPARISON.md) uses the same
policy validation cohorts and appears in tables 15/16 of the benchmark report.

Completed 30 fixed-factor confidence runs across five dataset labels, LLN/GTS and
three seeds, plus response/hybrid/neural-world, GRPO-LIST and outcome/MCTS pilots.
YAMBDA is a public pilot subset and VK slices are explicitly approximate. Test
evaluation remains unopened; the report preserves negative and uncertain results.
New implementations are under `src/mf_mdp/study` and `experiments/study`.

### Scientific Studio article

[Read the version 3.1 article (PDF)](../paper/article.pdf) · [LaTeX source](../paper/article.tex) ·
[41-source literature review](../paper/literature_review.csv) · [Submission checklist](../paper/SUBMISSION_CHECKLIST.txt)

Prepared for December 10, 2026 using the official ICLR 2026 template without a running
header. The article has 9 main-text pages, 3 reference pages, and 8 appendix pages.

Version 3.1 adds three vector illustrations: the policy loop, retrieval versus replay
contrasts, and an explanatory state-aliasing example. There are six figures in total,
four in the main text. The 41 cited sources and scientific conclusions are retained.

### Research question and evidence

When do better predictive models, state updates, and additional search improve
recommendation decisions? The article separates retrieval accuracy, response
prediction, mean fixed-outcome replay reward, and true simulator return.

![Matched cluster-policy comparisons](../paper/cluster_v3.png)

The updated synthesis uses completed H11–H13 evidence and audits the H14 draft:

| Experiment | Finding | Evidence scope |
|---|---|---|
| MovieLens reproduction | Static dot-product recall is close; static nDCG and the reported planning gains are not reproduced under our choices | Historical report |
| KuaiRec recency | Next-positive Recall@10 +.0294, but mean replay reward -.0884 | Completed H6 report |
| KuaiRec updates and search | Updated greedy gains +.0070 under LLN; extra item-level search contributes little in the tested replay | Completed H11/H12 reports |
| Cluster planning | LLN K=50 MCTS minus cluster-static +.01704; still -.16285 below item-static on matched users | Independently recomputed from saved per-user outputs |
| Catalog scale | Average leverage follows the analytic bound; observed return differences do not establish a universal monotone law | Ten saved scale cells recomputed |
| H14 representations | Factor consistency, time-unit, test-selection, and bootstrap defects prevent confirmatory interpretation | Source audit and reproduced invariant failure |
| Controlled Env-S | Stochastic minus optimistic return +.122, 95% CI [.115, .129] | Verified rerun |
| MF skips / budget scheduler | No demonstrated identity advantage over valid negative evidence; scheduler gain inconclusive with greater latency | Previously verified saved runs |

Replay assumes outcomes stay fixed under a different recommendation order. These
results do not establish causal gains for real users. The leverage bound d/N is a
catalog average, not a bound for every selected action.

### Revisions and build

The working branch remains H9 at `b2dca0e`. Newly fetched evidence is inspected from
`origin/h13/leverage-restoration` (`cdc7992`) and
`origin/h14/representation-sufficiency` (`3d11423`), without switching or merging.
See [the manuscript guide](../paper/ARTICLE.md) and [the new evidence audit](../paper/NEW_EVIDENCE_AUDIT.txt).

```bash
bash paper/build.sh
.venv/bin/python paper/check_article.py
.venv/bin/python paper/make_artifacts_v3.py
```

The PDF build needs Tectonic or latexmk and uses bundled figures. No raw dataset is
needed. `verify_new_evidence.py` recomputes the new comparisons when the ignored input
snapshots/downloads are present; `make_artifacts_v3.py` renders portable summaries.
The earlier `make_artifacts.py` retains MF and scheduler evidence verification.

The current working-tree suite has 107 passing tests. The inspected H13 snapshot has
119 passing tests and one skip; H14 has 13 passing tests and one skip. Existing tests
did not detect the new H14 scoring defect. No experiment was relaunched for article v3.

### Repository layout

```
src/mf_mdp/       Models, transitions, environments, planners, evaluation
experiments/     Research runners available on the current branch
docs/            Protocols, assumptions, results, and execution records
paper/           Version 3 manuscript, bibliography, figures, summaries, checks
studio/          Earlier presentation materials; not updated for article v3
outputs/         Local run artifacts and immutable inspection copies (git-ignored)
```

### Documentation

- [H9_MF_EXECUTION.md](../docs/H9_MF_EXECUTION.md) — **H9 MF results**: no demonstrated self-loop advantage over valid negative evidence; [Env-S results](../docs/H9_EXECUTION.md)
- [H10_BUDGET_ADAPTIVE_MCTS.md](../docs/H10_BUDGET_ADAPTIVE_MCTS.md) — multi-budget learned MCTS scheduler protocol; [results](../docs/H10_EXECUTION.md): inconclusive return gain, higher scheduling overhead
- [paper/ARTICLE.md](../paper/ARTICLE.md) — **version 3.1 manuscript guide** (current PDF, source, evidence, and build instructions) with [references.bib](../paper/references.bib)
- [RESEARCH_PLAN.md](../docs/RESEARCH_PLAN.md) — research questions and phase map
- [REPRODUCTION.md](../docs/REPRODUCTION.md) — reproduction protocol and verdict
- [PLANNING_DIAGNOSTICS.md](../docs/PLANNING_DIAGNOSTICS.md) — leverage/alignment analysis (+ audit addendum)
- [PHASE4_RESULTS.md](../docs/PHASE4_RESULTS.md) — reward/value model experiments
- [PHASE5_HYPOTHESES.md](../docs/PHASE5_HYPOTHESES.md) / [PHASE5_EXPERIMENT_PLAN.md](../docs/PHASE5_EXPERIMENT_PLAN.md) — frozen protocol
- [PHASE5_RESULTS.md](../docs/PHASE5_RESULTS.md) — **Phase 5 results** (gates A–E, H1–H3)
- [LITERATURE_REVIEW_PHASE5.md](../docs/LITERATURE_REVIEW_PHASE5.md) — comparison table
- [STUDIO.md](../docs/STUDIO.md) — course alignment (RU), experiment goal
- [EXPERIMENT_LOG.md](../docs/EXPERIMENT_LOG.md) — every run with metrics

### Status notes

- MF hyperparameters of the starting paper are unreported; ours are validation-selected
  and documented in [DECISIONS.md](../docs/DECISIONS.md).
- `V_logging` (logging-policy value) is never `V_target`; labeling contracts in
  [PHASE4_DESIGN.md](../docs/PHASE4_DESIGN.md).
- KuaiRand-1K and MovieLens data are git-ignored (public datasets; see
  [DATASETS.md](../docs/DATASETS.md)).
