# Official-source continuation, registered before evaluation

Owner's objective: reproduce arXiv:2607.02115v2; replace inadequate data
approximations with complete official source versions. Previous runs remain
unchanged. Official availability does not prove which files the article used.

## Sources and frozen comparisons

- **VK_IP:** complete official `ur0.01_ip0.01`, 191,625,941 interactions,
  99,893 users, 196,277 items before positive filtering.
- **VK_UP:** complete official `up0.01_ir0.01`, 38,404,921 interactions,
  100,000 users, 171,106 items before positive filtering.
- Revision: `084a18386e149a454dd6dbe0123478e75c6b09ce`. All 54 weekly files and
  item-duration metadata are pinned by upstream LFS SHA256 in
  `download_manifest.json`. No further popularity percentile is applied.
  Positive: timespent/duration >= .8, duration > 0, no explicit dislike.
  Official weeks 0–24/25/26 define GTS. Preserve row ordinal before filtering;
  weeks and rows are ordering evidence, not invented wall-clock timestamps.
- **KuaiRec:** existing complete version-2 small and big CSV matrices have
  4,676,570 and 12,530,806 rows. Predeclare the full 2 x 2 comparison:
  small/big x watch_ratio>=.8 / watch_ratio>2. The primary condition is
  **small/>2**, motivated by the official README's label example and the
  archive's small/2 convention. The strict comparison is reported explicitly;
  the article does not identify a matrix or numerical threshold.
  Retain timestamp precision at milliseconds. Missing timestamps have no
  human-readable time either: exclude them, with counts, without imputation.
- **ML-1M:** already the official source; reuse previous results unchanged.
- **YAMBDA:** already complete official50M listens, not a toy user subset.
  Do not assume that downloading a larger size recovers unpublished settings.
  Official YAMBDA ALS code deduplicates training pairs and ranks without
  excluding prior tracks. It does not establish the MF-MDP article's protocol.
  Register a separate **allow-history-repeat** evaluation on the same saved
  factors, histories, pools, users and all-target denominator. No within-list
  repeats. Re-select planner parameters on validation under that policy.
  Keep the original exclude-history evaluation visible. This isolates an
  evaluation rule, not the size or quality of the raw file.

## Frozen learning and evaluation

Use the previous matched runner unchanged for the 36 official-source jobs:
six conditions x LLN/GTS x seeds0/1/2. Original archive iALS training,
d48/alpha40/reg.1/10 iterations; counted interactions. Same ten methods,
150 test/50 validation users selected with cohort seed20261216, MCTS400/40/10,
gamma.95; article eta{.1,1} and c_uct{.3,1} selected by validation nDCG only.
Reuse original archive source guard and independent metric/hash verifier.
All catalog factors contribute to the precision matrix. VK actions are top5000
by training popularity; KuaiRec uses all train-active items. Cold/out-of-pool
and seen targets remain in the denominator of the default metric.

Changing data necessarily changes eligible users and catalog mappings. This is
not a paired comparison between the old and new datasets. Pair methods within
each frozen dataset/protocol/cohort, and average seeds before user bootstrap.
No source/threshold/split is selected by closeness to the published test number.

## Primary sources inspected

- Exact article source, section4.1: popular-item/user VK slices, Kuai high watch
  ratio, YAM listens>=80%, top5000 VK/YAM candidate pool; finer settings absent.
- https://huggingface.co/datasets/deepvk/VK-LSVD (pinned revision above).
- https://github.com/chongminggao/KuaiRec README, official statistics/label
  example `watch_ratio > 2.0`; its big matrix is not a newer dataset version.
- https://huggingface.co/datasets/yandex/yambda, pinned revision
  `4dcfdd370180347ac75f6ece07d76cac196e3da4`, benchmark
  `models/bpr_als/main.py` and `yambda/evaluation/ranking.py`.

Local source snapshots live in ignored `outputs/official_data/source_audit/`;
server worktree `/root/work/mf-mdp-official-data`. Retain downloads, hashes,
event attrition, prepared split manifests, predictions, selections and process
exit records. Do not equate launch success with completed results.

## Additional YAMBDA boundary diagnostic, registered before its execution

Inspection of the pinned official `benchmarks/yambda/constants.py` gives
LAST_TIMESTAMP=26,000,000, TEST_SIZE=86,400, VAL_SIZE=86,400, GAP_SIZE=1,800.
The official split helper therefore defines train t<25,823,600, validation
25,825,400<=t<25,911,800 and test t>=25,913,600. Gaps are excluded. This is
substantially shorter than our quantile test window, and is a source-based
reason for an additional condition, not a fit to a reported metric.

Run seeds0/1/2 on these boundaries with counted training and the **article's
80%** threshold (official YAM benchmark uses50%). Keep our train-before-validation
factors fixed and add observed validation to test profiles; do not silently
adopt the separate benchmark's post-selection refit or binary training pairs.
Evaluate history repeats excluded/allowed on the same saved factors for each
seed, six evaluations total. This isolates time boundaries and repeat policy;
it is not claimed to reproduce the entire external benchmark pipeline or an
unknown author configuration. Retain all earlier conditions in the report.

## ML-1M validation selection, registered before its execution

The official MovieLens source already matches; the article's MF settings are
unknown. Evaluate d{64,128} x alpha{10,40} x lambda{.1,1}, 20 iterations, seed0
on up to1000 fixed validation users per protocol. Select by **ordinary Static-dot
validation nDCG**, ties to the earlier grid entry. This gives eight candidates
per protocol, 16 validation-only fits. No published or local test result enters
selection. Evaluate the selected profile on the existing150 test users with
all ten methods and seeds0/1/2; reuse the selected seed0 factors. Retain the
original d48/alpha40/lambda.1/10-iteration baseline in the report. This is a
validation-led diagnostic for missing settings, not recovered author settings.

## Interpretation clarification after checking the exact article text

The article explicitly defines available actions as **unconsumed items** in
section2.1. Consequently, the allow-history-repeat YAMBDA runs intentionally
depart from the article's action space. They diagnose the sensitivity to a
different music-benchmark convention; numerical closeness under that convention
cannot count as reproducing the article. All original run conditions and
reported negative results are retained.
