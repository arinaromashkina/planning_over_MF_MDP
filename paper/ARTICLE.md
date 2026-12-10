# Version 3.1 manuscript — December 10, 2026

**Beyond Predictive Accuracy: Evaluating Planning over Matrix-Factorization States**

Arina Romashkina — Central University.

The authoritative article is [article.tex](article.tex), compiled as [article.pdf](article.pdf).
It uses the official ICLR 2026 layout with no running header; the author affiliation is Central University.
The English manuscript has **9 main-text pages, 3 reference pages, and 8 appendix pages**.
The abstract contains 223 words. All **41 bibliography entries are cited**; 25 are from
2021–2026. Metadata, relevance, and source verification are in
[literature_review.csv](literature_review.csv).

## Additional illustrations in version 3.1

The manuscript now has **six figures**, including four in the main text. Three new
vector illustrations explain the policy loop, show how retrieval and decision effects
differ, and demonstrate loss of event order in an MF state. The original cluster,
budget, and scale figures remain. Exact replay values are retained in an appendix
table. The diagrams are explanatory; they are not new empirical results.

## What changed after the pull

The new evidence is on fetched branches, not in the current H9 working tree. Version 3
uses H11–H13 from `origin/h13/leverage-restoration` (`cdc7992`) and audits H14 from
`origin/h14/representation-sufficiency` (`3d11423`). It also reviews the H1–H4 synthesis
at `233cf02`. No branch switch, merge, or source-code repair was needed for the article.

The main comparison now separates prediction, retrieval, ordinary state updates, and
additional search. The new completed results show that improved predictive metrics do
not guarantee better mean replay reward. Cluster MCTS improves over cluster-static,
but remains substantially worse than item-static on matched users. This is a positive
within-class contrast, not an overall recommender improvement or a causal leverage test.

**H14 is not confirmatory evidence.** The audit found inconsistent factor matrices in
evaluation, a time-unit error, test-fold tuning, incorrect bootstrap multiplicities,
and other evaluation limitations. Its historical numbers are labeled in appendix E.
See [NEW_EVIDENCE_AUDIT.txt](NEW_EVIDENCE_AUDIT.txt) for exact evidence and follow-up scope.

## Build and verification

From the repository root:

```bash
bash paper/build.sh
.venv/bin/python paper/check_article.py
.venv/bin/python paper/make_artifacts_v3.py
.venv/bin/python paper/make_visuals.py
```

The first command needs Tectonic or latexmk; all figures and tables are bundled.
The second checks citations, abstract length, evidence consistency, cross-references,
and PDF layout. The third redraws the cluster and scale figures from portable aggregates; the fourth
redraws the added diagrams and the retrieval/replay comparison.
None of these commands trains models or requires a raw dataset.

`verify_new_evidence.py` independently recomputes 24 matched cluster contrasts, ten
scale cells, and the H14 scoring invariant check. It requires the immutable snapshots
and downloaded inputs in `outputs/article_v3/`; input paths and SHA-256 hashes are in
[evidence/input_manifest.json](evidence/input_manifest.json).
`make_artifacts.py` retains the previous verification of 570 MF return-array means
and 72 contrast means and renders the budget figure and MF table from saved runs.

Historical alignment and candidate-pool results are explicitly report-level evidence;
their full raw outputs were not locally recovered or regenerated. The H13 snapshot
suite passed 119 tests with one skip; H14 passed 13 with one skip. Existing tests did
not catch the newly demonstrated H14 scoring defect.

## Submission and template

See [SUBMISSION_CHECKLIST.txt](SUBMISSION_CHECKLIST.txt). The source ZIP is generated
under `outputs/article_v3_1/mf_mdp_article_v3_1_sources.zip`. Local files have not been pushed or submitted to a group table.
The presentation was outside this article task and still needs updating before reuse.

The unmodified style and bibliography style come from the
[official ICLR 2026 template](https://github.com/ICLR/Master-Template/blob/master/iclr2026.zip).
The document suppresses the running header and its rule, without claiming ICLR acceptance.
