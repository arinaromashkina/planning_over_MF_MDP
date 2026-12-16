# Executed archive versus article-formula comparison

Requested by the owner on 2026-12-16: execute the supplied archive itself,
execute the article implementation, compare both across five benchmarks and
against the published numbers. This supersedes the earlier formula-only audit
as the current experiment objective. Earlier results are preserved separately.

## Two complementary tracks

1. **Native archive:** actual `mctsals.experiment.run`, original loaders,
   training, state, index, static, sequential greedy and MCTS implementations.
   All 11 Python source hashes must match the supplied archive before import.
   Thin wrappers only record returned rankings; a parity test verifies that
   instrumentation leaves all original metrics unchanged. No CatBoost/session
   rollout extension is included in this core planner comparison.
2. **Matched comparison:** same data, training matrix, item factors, histories,
   candidate pool, users and target denominator for the original archive
   planners and the article-formula planners. The archive's original counted
   iALS trainer supplies the shared factors. A tested index adapter maps a
   restricted pool to global IDs; it delegates search to the original index.
   GTS is supplied by the common evaluation harness, not claimed to exist in
   the original archive pipeline.

Published targets: ../reproduction/paper_targets.csv, checked against all 200
numeric cells in the exact arXiv:2607.02115v2 public TeX source. Neither the PDF
nor the public source includes the missing experimental configurations.

## Native archive runs

- ML-100k: one seed0 control, d32, alpha40, reg.1,10 ALS iterations,150 users,
  matching the notebook's declared configuration for static/greedy/MCTS.
- ML-1M, KuaiRec, YAMBDA-likes and the single bundled VK slice: seeds0/1/2,
  d48,alpha40,reg.1,10 iterations,150 users per seed. ML-1M uses the archive's
  supported1M loader with the available GroupLens ratings file.
- Original last5 split, original three-pass min5 activity filtering, original
  seed-dependent user shuffle. No separate validation in this native track.
- Original MCTS400 iterations,width40,horizon10,gamma.95,c_uct.3,
  posterior dot +.1 alignment, blend_beta.4. No source patches.
- Native KuaiRec uses watch_ratio>=2, native YAMBDA uses likes. Those cannot
  be silently substituted for the common datasets or article rows.

## Common datasets and splits

- ML-1M: ratings>=4.
- KuaiRec small_matrix: watch_ratio>=.8 (assumption; numerical article threshold
  unknown). Drop65,874 positive rows with missing timestamp, retain2,152,850
  timestamped positives. Native archive retains its original loader behavior.
- YAMBDA: **all**46,467,212 events in the pinned public50m listens source;
  played_ratio_pct>=80 yields27,575,850 positives,9,198 users,610,922 items.
  This is not the previous86-user pilot or the archive's likes data.
- VK_IP/VK_UP: previously authorized public approximations in sources_server.json.
  Keep the approximate label in every table. The precise article slices remain
  unavailable. Prepared positivity is watch ratio>=.8 without explicit dislike.
- No future-dependent activity filtering in the common track. Require at least
  three training events and a nonempty heldout block to evaluate a user.
- LLN: last5 positive events for test, preceding5 for validation. Ties preserve
  source row order; LLN is not a strictly separated timestamp protocol.
- GTS ML/Kuai/YAMBDA: global positive-event timestamp80/90% quantiles, whole
  tied timestamp groups assigned to the earlier interval. VK: official weeks
  0–24 train,25 validation,26 test; this is ordered GTS, not wall-clock timestamps.
- Factors use train only. Validation roots use train history; test roots use
  train+validation history. No test interaction is added before scoring a list.
- Repeats count: r_ui=number of positive training events, p_ui=1[r_ui>0],
  c_ui=1+40*r_ui. Both families share the archive trainer's actual CSR counts.
- Full catalog factors/Gram are retained. For YAMBDA/VK, actions are restricted
  to top5000 items by training event count; ML/Kuai use all train-active items.
  Seen objects are excluded from recommendations. Cold/out-of-pool/seen targets
  remain in the denominator, matching the archive's all-heldout-target metric.
  Save seen-target counts, pool coverage and reachable Recall ceiling separately.

## Methods and selection

Each of5 datasets x2 protocols x3 factor seeds uses the same fixed user cohort
across methods and seeds: up to50 validation users and150 test users, sampled
with seed20261216. All eligible users are used if fewer are available. Native
archive sampling is different and its results are shown in a separate table.

Shared factor settings: d48,alpha40,lambda.1,10 iterations, archive initialization.

- Archive Static-dot: original history-only ridge profile and original retrieval.
- Archive Greedy-dot: original sequential profile updates; **not** Plan-1.
- Archive MCTS-blend: original planner and default400/40/.95/.3/.1/.4 settings.
- Article Static-dot and Static-cosine: eq.2 profile with full-catalog baseline.
- Article Plan-1: both pre/post relevance readings, dot and cosine. Unit additive
  transition eqs.5–7; eta in {.1,1} selected separately on validation nDCG.
- Article MCTS: eq.8 pre-action cosine reward, eq.10 cosine-prior UCT,
  return-to-go backpropagation, Q-trajectory output.400 simulations,width40,
  horizon10,gamma.95; eta from pre-cos Plan-1; c_uct in {.3,1} selected on
  validation nDCG. Ties select the first/smaller hyperparameter.

Unreported article choices remain explicit: exact cosine candidate retrieval,
lazy child construction, one-step maximum leaf value, terminal value0,
normalized reward(r+1)/(2+eta), deterministic ties, greedy completion of a
short searched path. Save actual searched/tail length.400 iterations in the
two implementations does **not** mean equal transition count or runtime;
the original expands a full child batch, the paper implementation constructs
children lazily. Latencies are descriptive, not a controlled serving benchmark.

## Evidence and reporting

- Save source/input hashes, software versions, factors, selected parameters,
  per-user rankings and target sets, tree diagnostics, progress and child exits.
- Independently recompute Recall=hits/|distinct heldout targets| and binary
  log2 nDCG. Verify unique recommendations, common cohorts and all artifact hashes.
- Report mean ± sample SD across three factor seeds; keep native versus matched
  sampling distinctions. No settings selected by distance to published test values.
- Same-user paired comparisons average differences over seeds before user
  bootstrap. Label intervals exploratory; do not copy article significance stars.
- Do not infer exact reproduction from numerical proximity when splits,
  cohorts, item pools or source slices are unknown/different.

Environment: isolated Python 3.11.18, NumPy 2.2.6, SciPy 1.15.3, pandas 2.2.3,
PyArrow 19.0.1, FAISS 1.10.0, tqdm 4.67.1. All within declared archive constraints.
One BLAS/FAISS thread per worker. Archive dependencies have lower bounds rather
than an exact lock; a separate ML-100k NumPy 1.26.4 diagnostic checks sensitivity
to that ambiguity without replacing the main registered environment.

Code: experiments/archive_comparison/. Server: /root/work/mf-mdp-archive-v-paper.
Main queues: outputs/native_20261216 (13 jobs), outputs/matched_20261216 (30 jobs).
Prepared inputs: data/common_v1. Original source/data: vendor_archive (ignored).
All jobs refuse to overwrite existing output directories.
