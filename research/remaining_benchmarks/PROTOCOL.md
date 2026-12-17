# Remaining benchmarks: YAMBDA, VK_IP and VK_UP

Registered before the new comparisons. Six conditions: each dataset x LLN/GTS.
Goal: test whether reward-matched search improves ranking, while keeping Recall,
strong static controls and all negative conditions visible. No claim to recover
unknown author settings or to use a pristine confirmatory holdout.

## Data and factors

Reuse the verified prepared splits without changes: full official50M YAMBDA
listens; complete official VK_IP and VK_UP slices. Positive filters, chronology,
LLN5+5, GTS boundaries and all-target denominators remain as previously documented.
All-catalog iALS training and precision Gram. Actions remain train-popularity
TOP5000, exclude history. Do not silently allow music repeats or remove targets
outside the action pool. Report reachable-target coverage and metric ceilings.

Reuse completed seed0 d48/alpha40/reg.1 learning curves and factors from
planning_gain (epochs1/5/10/20/40/80). Add d64/alpha5/reg1,
d64/alpha20/reg1,d128/alpha5/reg10, each80epochs with the same six checkpoints,
initialization, explicit confidence and audited implicit0.7.3 GPU backend.
Select profile/checkpoint by validation dot nDCG on the SAME fixed up-to1000
users as the previous learning curves (cohort seed20261217). Ties earlier profile
then epoch. Selection never uses test results or closeness to paper numbers.
Freeze hyperparameters/epoch for seeds1/2. Keep reused profile0 visible in logs.

## Matched evaluation

Planner validation: up to1000 users, exactly the MF validation cohort, seed0
factors. Test: up to2000 fixed users per condition, sampling seed20261219, shared
by all methods and factor seeds0/1/2. These are sampled evaluation cohorts, not
all users; full prepared data still enter training.

Candidate-catalog methods: popularity, dot, cosine, unit/post-dot Plan-1,
matched/post-dot Plan-1, item norm, leverage-only. Search pool: union root top50
dot and top50 matched Plan-1, max100. Its membership is fixed during search.
Report norm/popularity/cosine controls INSIDE that exact pool from the outset.
The best static comparator is selected by validation nDCG among all eight static
controls (catalog popularity/dot/cosine/norm/leverage and three pool controls).

Search reuses the tested action-kernel implementation from planning_followup:
matched first-positive confidence replacement, post-transition dot reward, eta0,
gamma.95,horizon10, standard UCT, complete greedy remaining-horizon rollout.
Grid: beam_width8/32 with expansion10; MCTS width3/10 x simulations256/1024,
c_uct.05. Include greedy and a greedy control with the chosen tree's width.
Select beam/MCTS by validation nDCG, fixed-enumeration ties, and preserve those
choices for all tests. Selected-tree aliases reuse already computed rankings.

## Verification and interpretation

Track actual queue exits, source/input/config/factor hashes. Verify equations
with the already tested kernel and native ALS parity; independently recalculate
retrieval metrics, validation choices, shared targets and bootstrap contrasts.
Average factor seeds per user before10000 paired user bootstrap resamples.
Intervals are exploratory, without multiple-comparison correction. Primary
contrasts: selected tree minus greedy, matched Plan-1 and validation-best static;
report Recall and nDCG together. Include method latency and actual tree depth.

No new dataset filtering, rolling split search or learned reward/value model in
this series. Static controls on the restricted pool are now preregistered (they
were added post-hoc in the previous followup). Raw datasets, factors and user
predictions stay outside Git. Reuse previous results without overwriting them.
Keep H14 stopped; no unrelated queues are resumed.

## Numerical retry record

Before any planner validation or test evaluation, the YAMBDA LLN d128/alpha5/
reg10 fit failed the unchanged sampled residual threshold at epoch10
(max .012027 > .002, median 2.12e-7). An independent numerical-only repeat of
the same ten-iteration fit at CG64 did not reproduce it (max3.14e-7);
a separate CG128 probe also passed. This does not establish a root cause.
Retry that failed production fit once with the ORIGINAL CG64 configuration,
retain the first failure under outputs/failed_attempts, and preserve the two
already completed fits. Do not relax numerical thresholds or select from a
failed fit's checkpoints. The two probe fits do not enter model selection.
The evaluation queue stopped before producing any rankings and is restarted.
