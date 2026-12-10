# Scientific Studio — article version 3.1

Current deliverable: [article.pdf](../paper/article.pdf), with
[LaTeX source](../paper/article.tex), prepared for **December 10, 2026**.
MSU peer review: **December 11, 2026**.

Title: **Beyond Predictive Accuracy: Evaluating Planning over Matrix-Factorization States**.

## Requirements

All eight PDFs in `SC_STUDIO_INFO/` were reviewed. The English manuscript uses the
ICLR 2026 template: 9 main-text pages, 3 reference pages, 8 appendix pages; a 223-word
abstract; 41 sources, all cited; 25 sources dated 2021–2026. Stable terminology is
defined in appendix A. The formal problem, objectives, analytic properties,
evaluation algorithm, uncertainty, baselines, limitations, and reproducibility are
included. Detailed mapping: [SUBMISSION_CHECKLIST.txt](../paper/SUBMISSION_CHECKLIST.txt).

The version 3.1 illustration update adds the system diagram, a retrieval/replay
comparison, and an illustrative aliasing example. Six figures are included, four in
the main text. Figure exports are vector PDFs with PNG previews.

## Updated synthesis

The article separates prediction, retrieval, ordinary updates, and additional search.
Completed KuaiRec results show that a predictive gain need not improve mean replay
reward. Cluster MCTS improves over cluster-static, but still loses to item-static on
matched users. Some controlled environments show positive planning gains. The
catalog-average leverage bound is not presented as a universal performance law.

New evidence was read from fetched branches H11–H14. H13 raw cluster and scale files
were downloaded and independently recomputed. H14 contains evaluation defects and
unfinished cells, so its numbers are labeled historical/exploratory. The audit is
in appendix E and [NEW_EVIDENCE_AUDIT.txt](../paper/NEW_EVIDENCE_AUDIT.txt).

## Verification and delivery

Build: `bash paper/build.sh`. Validate: `.venv/bin/python paper/check_article.py`.
The new verification script checks 24 cluster contrasts, ten scale cells, and a
reproduced H14 factor-consistency failure. Earlier checks of Env-S, 570 MF arrays,
72 MF contrasts, and 1920 scheduler policy tables remain valid for those runs.
Report-only H11/H12 results are distinguished from recomputed outputs.

Local article files have not been pushed or placed in the group's submission table.
The source ZIP is under `outputs/article_v3_1/`. The public repository URL was checked
previously, but it does not yet contain these local changes. Earlier slides require
updating before reuse. The author affiliation is Central University, as confirmed by the user.
