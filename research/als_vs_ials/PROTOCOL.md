# ALS history fold-in versus exact iALS replacement — December 27, 2026

Registered before new metrics. Goal: isolate state/transition formulas and make
another bounded attempt to reproduce arXiv:2607.02115v2 using cosine relevance.
The supplied archive trains iALS factors but folds users in by history-only
unit-weight ridge regression. The article itself specifies all-catalog iALS
states and an additive unit-observation transition. These are distinct baselines.

## Frozen inputs and representation

Use the existing official prepared splits for ML-1M, KuaiRec small/watch_ratio>2,
YAMBDA full50M listens, and official VK_IP/VK_UP, both LLN/GTS. No new filtering,
target deletion, repeat permission or temporal boundaries. Reuse the previously
validation-selected factors for seeds0/1/2 from planning_gain (ML/Kuai) and
remaining_benchmarks (YAMBDA/VK). All variants within a seed share exactly V,
the original regularization and alpha. This is a fixed-representation comparison,
not end-to-end retraining of different MF objectives.

Validation uses the existing up-to1000 users, sampling seed20261217. Test uses
up-to2000 users, seed20261219. Search uses a nested up-to500-user subset, sampled
with seed20261227, identical across variants/seeds. Full-catalog precision Gram;
original action catalogs (top5000 for VK/YAMBDA), no consumed recommendations;
all distinct targets in denominators. These are exploratory reused test periods.

## Historical intensity

Recover event strengths from original public source files without changing event
identity/order: MovieLens rating/5, clipped listen/view ratio in[0,1] otherwise.
Reconstruct and assert equality of every history/validation/test item sequence
and offset against the old prepared split. Normalize strengths by their positive
TRAIN mean only. Test labels/strengths never enter state construction; test roots
may include validation history, exactly as before. Hypothetical positives have
normalized strength1. KuaiRec >2 with clipped ratio is structurally constant,
so C4=C3 and the intensity hypothesis is not identifiable there.

## Formula comparison

Variants:
- A0: exact archive history multiplicities, c_i=n_i, background0; delta=kappa=1.
- C0: binary history ALS, c_i=1[n_i>0], background0; delta=kappa=1.
- C1: every catalog confidence1; first positive delta0,kappa1.
- C2: confidence1+p_i; first positive delta1,kappa2.
- C3-bin: confidence1+alpha*p_i; first positive alpha,1+alpha.
- C3: confidence1+alpha*n_i; first positive alpha,1+alpha.
- C4: confidence1+alpha*normalized_strength_sum; same hypothetical first positive.
- paper_unit: C3 root with the article's additive delta1,kappa1 transition.

Report full-catalog Static-dot, Static-cosine, post-fold-in Plan-1(dot,eta0),
Plan-1(cosine,eta0), Plan-1(cosine,eta.1), plus popularity/item norm controls.
Primary formula comparisons keep V/lambda/alpha/scoring fixed. C1−C0 isolates
background; C2−C1 isolates a unit confidence increase; C3−C3-bin isolates repeats;
C4−C3 isolates intensity; C3−paper_unit isolates the transition. A0 remains
separate from binary C0 on repeated data.

For matched search, one fixed common pool per user is the union of root C3
top50 dot, top50 cosine and top50 post-cosine Plan-1(eta.1), at most150items.
Include static/policy controls inside this same pool for every state variant.
Greedy and MCTS use post-transition cosine + eta/(1+abs(self_shift)), eta.1,
gamma.95,horizon10. Fixed MCTS budget256,width5,c_uct.1, cosine-prior UCT,
discounted return-to-go and Q-path readout. Closed-form leaf estimate is the
best immediate normalized reward times the remaining geometric horizon;
no rollout. This leaf definition is our explicit choice, absent from the paper.
Report actual searched prefix and greedy completion separately.

## Bounded reproduction attempt

For A0, paper_unit and C3, separately calibrate fold-in regularization multipliers
{.1,1,10,100} and eta{0,.1,1} on validation post-cosine Plan-1 nDCG, seed0.
Freeze choices for all three test seeds. This track may improve a complete
configuration but cannot isolate a formula effect; keep it separate.
Also retain the paper's pre-transition cosine reward as an explicit control
for paper_unit. Published Static/Plan-1/Plan-K numbers are descriptive targets,
never a selection criterion. Do not select datasets or test cohorts by proximity
to them. Main formula tables always show the fixed-regularization variants.

## Verification

Test initial states and multi-step transitions against independent dense solves,
including unit/additive versus replacement semantics, repeated observations,
constant confidence, and C4=f1 identities. Verify exact action-kernel cosine
norm updates against latent-space recomputation and tiny exhaustive search.
Check actual source/input/factor hashes, job exits, unique/shared users/targets,
recompute every metric, and verify validation argmax and identical test settings.
Paired user bootstrap10000 after averaging factor seeds, exploratory unadjusted
95% intervals, Recall and nDCG together. Preserve failed attempts and original
outputs. Do not resume H14. Raw sources, factors and user rankings remain outside Git.
