# Locked follow-up: one-step replication and matched deeper search

Registered before new outcome evaluation, 2026-12-17. Primary question: does the
previous KuaiRec GTS Plan-1 matched/post-dot signal persist, and does search add
value when its transition AND reward match that successful one-step rule?
This is exploratory robustness work. Existing public datasets, users and periods
have appeared in prior analyses. New rolling splits are not an untouched external
confirmatory dataset. Do not select a split or report based on test performance.

## A. Expand the frozen-rule comparison

Use all eligible validation and test users of the existing ML-1M/KuaiRec LLN/GTS
splits, three saved validation-selected factor seeds from planning_gain. No fits
or planner tuning. Methods: popularity, dot, cosine, unit/post-dot Plan-1,
matched/post-dot Plan-1, leverage-only, item-norm. The latter two are diagnostic
controls. Primary fixed method is matched/post-dot Plan-1, eta0; confidence changes
from1,p0 to1+alpha,p1. Select the best ordinary baseline (popularity/dot/cosine)
using seed0 validation only, before reading new full-cohort test metrics.
All-target denominators, no history repeats, same histories and catalog per run.

## B. Two predefined rolling GTS windows

ML-1M and official KuaiRec small/watch_ratio>2. Preserve source filters and ties;
exclude missing timestamps. Boundaries from global positive-event time quantiles:
W1=train<=50%, validation(50%,60%], test(60%,70%];
W2=train<=70%, validation(70%,80%], test(80%,90%].
Later events do not enter factors, profiles, popularity or action pools. ID maps
may cover the full source as before; inactive item factors are exactly zero.
Training-only candidate catalog; all distinct future targets stay in denominators.
Eligibility: at least3 training events and at least1 target in the relevant stage.

For each condition, fit four profiles (d,alpha,lambda):
(48,40,.1),(64,5,1),(64,20,1),(128,5,10),80 iterations, seed0.
Select profile/checkpoint1/5/10/20/40/80 by dot validation nDCG on ALL eligible
validation users; ties earlier profile then epoch. Freeze for seeds1/2. Evaluate
all seven methods from A on all eligible test users. Baseline selection uses the
same validation users. Original source splits/results remain intact.

## C. Match the reward and increase actual search depth

Original ML-1M and KuaiRec GTS; reuse prior selected factors. All search uses the
same matched confidence transition, POST-transition dot reward, eta0, horizon10,
gamma.95. This corrects the previous comparison's pre/post reward mismatch.
A fixed per-user search pool is the union of root top50 dot and top50 matched
Plan-1 (at most100 items). It contains each unrestricted baseline's top10.
Within that pool candidates are ranked by current post-transition reward.
The pool stays fixed during search; this is a documented empirical variant,
not the paper's moving full-catalog nearest-neighbor expansion.

Use the exact action-kernel representation K=V_pool P V_pool^T, q=V_pool u:
K+=K-delta*K[:,a]*K[a,:]/(1+delta*K[a,a]),
q+=q+K[:,a]*(kappa-delta*q[a])/(1+delta*K[a,a]).
Matched delta=alpha,kappa=1+alpha. Validate against latent-space transitions and
exhaustive small searches before running real evaluations. No learned value model.

Validation: up to500 eligible users, deterministic seed20261218; seed0 factors.
Fixed grid: beam(beam_width8 or32,width10); MCTS(width3 or10,simulations256 or1024,
c_uct.05), plus ordinary full-pool greedy. MCTS uses complete greedy remaining-
horizon rollouts, standard UCT exploration (without cosine prior), and Q-path
readout. Preserve actual searched prefix/tail length.
Select beam/MCTS by validation nDCG, ties enumeration. Test up to500 fixed users,
three factor seeds, frozen choices. Compare against full-catalog popularity/dot/
cosine/Plan-1, full-pool greedy and greedy with the selected tree's width.
Report matched subset effects, not means from differently sized populations.

## Evidence and inference

Track inputs/configs/runtime source hashes, factors, individual rankings and
actual queue exits. Verify metrics independently. Report each condition and
seed; average seeds per user before paired user bootstrap10000. No multiple-
comparison correction; describe intervals as exploratory. Primary contrasts:
fixed Plan-1 minus dot and validation-best ordinary baseline; selected tree minus
Plan-1 and matched-width greedy. Report all negative conditions. Raw data,
factors and per-user predictions remain outside Git. Keep H14 stopped.

## Diagnostic addendum after the expanded controls, before search completion

Full-catalog item norm substantially outperformed Plan-1 on expanded KuaiRec GTS.
Because search uses a restricted pool, add post-hoc norm/popularity/cosine controls
on the EXACT saved search pools and users. A separate runner reads frozen search
outputs after completion; it neither changes search nor selects configurations.
Report these as secondary diagnostic comparisons. Initial protocol and runtime
are preserved in commit0b040b2; this addendum is not claimed to be preregistered.
