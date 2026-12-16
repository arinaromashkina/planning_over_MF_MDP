# Study v1 contracts

The specification is the owner-provided `new_experiment/01_PROTOCOL.md`. These
adapters implement the first validation series. They do not claim that every
interface or sensitivity experiment in the specification is complete.

## Mathematical state

`FactorSpace(V, lambda, item_keys)` owns immutable raw factors, their Gram matrix
and row order. `State` owns read-only `P,u` plus an immutable sparse ledger of
full `(c,p)` pairs, background confidence, factor-space ID and parent version.
`initialize`, `preview`, `commit`, `score_many`, and `from_history` live in
`src/mf_mdp/study/ials.py`. Preview never constructs candidate child matrices.

`delta = c_new-c_old`, `kappa = c_new*p_new-c_old*p_old`. Negative delta is valid
when it replaces a larger nonnegative confidence; negative full confidence is
always invalid. An unsafe denominator triggers full recomputation. Downdates
also check positive definiteness. States initialized at condition number >=1e8
use the full catalog solve for previews and commits; they are excluded from the
fast path. Very large updates also rebuild to avoid catastrophic cancellation.
The constant-confidence cache is bound to the
FactorSpace and applies only to C1. No float32 or end-to-end speed claim is made.

`OutcomeState` separately owns the shown-item set. Accept updates the pair;
pass leaves MF unchanged; explicit dislike increases confidence in zero. Every
outcome masks the chosen item. Explicit dislikes are never synthesized from
unobserved items or short watches.

## Temporal data

`Events` retains positive/nonpositive observations and strength. Known exposure
is a dataset capability, not inferred from a missing row. Splits assign complete
timestamp groups to F/L/V/T. Official VK GTS uses week order and original row
ordinal, with no fabricated wall-clock timestamps. Only F positive events train
factors. Roots exclude previously observed items; cold targets remain in the
denominator. All ties use stable ascending item IDs.

Response features are extracted before the current outcome. All tied events use
one pre-group state. Prediction and transition are separate calls. The neural
world transition never calls the analytic kernel inside an imagined step.

## LIST and SIM

LIST returns all items before observing any real response. Particle LIST gives
all particles the same action prefix and averages their scores before choosing
one next item. GRPO-LIST uses the root state and selected-item prefix only.
The current empirical suite does not include GRPO-SIM: J0 failed calibration.

GRPO stores the ordered support, masks, old log probabilities and prefix means.
Advantages are normalized within each root with population standard deviation.
KL is exact on the shared masked support. REINFORCE uses a leave-one-out group
baseline and one update on fresh samples. Rewards are computed once per list.

## Artifact integrity

Completed runs include manifests, scientific artifacts, configuration, source
hashes, status and independent verification. Never overwrite an experiment run.
The verifier recomputes metrics without importing the production metric helper.
Root IDs, user IDs and raw predictions remain under ignored `outputs/`; checked
aggregate tables are stored under `research/report/`.

An early status-hash ordering defect is repaired only when *every scientific
artifact still matches* its original hash. The repair preserves the old manifest
and records the cause. It refuses to repair changed model or prediction files.

Primary uncertainty is a user-cluster bootstrap after averaging paired seeds.
Validation intervals are descriptive. No final hypothesis verdict is inferred
from an uncorrected validation p-value or a two-user cohort.
