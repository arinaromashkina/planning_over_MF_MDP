# Stronger MF and useful planning — registered 2026-12-17

The owner changes the objective: do not wait for missing author settings. Test
whether the MF baseline was undertrained, and seek a measured planning gain
against strong, explicitly shown static baselines. This is a new empirical study,
not a claim to recover the author's unpublished configuration.

## Representation learning

Keep the official-data continuation's splits, positive filters, all-catalog
training and top5000 VK/YAMBDA action pools. No history repeats. KuaiRec primary
condition remains small/watch_ratio>2. All-target denominators remain unchanged.

Use the SAME count confidence c=1+alpha*count and normal initialization as the
archive. Accelerate with implicit0.7.3 GPU float32,64 CG steps, validated against
exact dense solves and the old ML-1M fit. Validation profiles are recomputed by
exact float64 Cholesky solves; never use stale user factors from before the last
item update. Check independent loss and last-updated-item normal-equation residuals.
Reject a run if max sampled relative residual>.002 or loss disagreement>.3%.

1. All five datasets x LLN/GTS: fixed old d48/alpha40/reg.1, seed0,80 iterations.
   Record epochs1,5,10,20,40,80, training loss and validation dot/cosine/popularity.
   This isolates additional iterations on a fixed problem/backend/initialization.
2. ML-1M and KuaiRec, both protocols: profile grid
   (d,alpha,lambda)=(48,40,.1),(64,5,1),(64,20,1),(128,5,1),
   (128,20,1),(128,5,10),(128,20,10),(256,5,1),80 iterations each.
   ML additionally retains the previous validation winner: LLN(128,10,1),
   GTS(64,10,.1). Select profile AND epoch from all fixed checkpoints by validation Static-dot nDCG.
   Ties prefer earlier profile then earlier epoch. No test distance enters selection.
3. Use up to1000 fixed validation users (cohort seed20261217). Keep the original
   d48/10-iteration baseline visible. Quantify undertraining from learning curves;
   declining training loss alone is not evidence that recommendation quality improves.

## Planning on the selected strong representation

Compare static popularity, dot, cosine, independent Plan-1, sequential greedy,
beam search and MCTS on the SAME fixed item factors and user histories. Separate
gain over dot from gain over cosine and from gain over sequential greedy.

Test two explicitly named optimistic transitions:
- article unit-addition: deltaA=vv', deltab=v;
- training-consistent first positive: confidence1,p0 -> confidence1+alpha,p1,
  deltaA=alpha*vv', deltab=(1+alpha)*v. This is a new confidence-consistent
  condition, not the article's unit-addition equation.

Reward relevance dot/cosine and weight eta{0,.1,1} are validation choices.
Plan-1 checks pre/post-transition relevance, with the self-shift bonus stated
explicitly. Tree methods use pre-transition reward. MCTS must use a leaf value
for the remaining horizon, preventing different explored path lengths from
receiving incomparable truncated returns. Preserve the old MCTS as a control.
The exact finite planner grid is saved before its evaluation; no test-dependent
planner changes are allowed within a registered batch.

Select planners on validation only. Evaluate all retained families with three
factor seeds and a shared fixed test cohort of200 users (seed20261217). The
previous test periods have already been inspected: results are exploratory,
not a newly untouched confirmatory holdout. Report paired user bootstrap after
averaging seeds, all negative conditions, full configs and actual completion.

Raw data, factor checkpoints and per-user predictions stay outside Git. Source
hashes, aggregate curves/results and clear Russian explanations are tracked.
H14 processes encountered running were reversibly SIGSTOP-paused under the
owner's previous stop instruction. Their PID/start-time record is retained on
the server; do not silently resume them or delete their outputs.

Before the production launch, the ML-1M pipeline smoke showed that validation
quality can peak earlier than iteration10. Selection therefore includes the
entire fixed checkpoint list, including1 and5; the training still runs to80.
This is validation-based early stopping, not a selection from test outcomes.
