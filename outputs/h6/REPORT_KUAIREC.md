# H6 E5 — KuaiRec: decision-level validation of dynamic fold-in on a fully-observed dataset

**Date:** 2026-12-05 · **Branch:** `h6/dynamic-user-embedding` · **Protocol:**
`docs/H6_KUAIREC_PROTOCOL.md` (pre-registered 2026-12-05, Amendments 1–2 before the
confirmatory run) · **Data:** KuaiRec `small_matrix.csv` (Zenodo 18164998) ·
**Code:** `experiments/h6/run_kuairec_foldin.py`, `src/mf_mdp/data/kuairec.py`,
`tests/test_h6_kuairec.py` (26 tests; full suite 98 green on the server) ·
**Raw results:** `outputs/h6/kuairec_foldin_full.json` (main, tau_pos=1.0),
`outputs/h6/kuairec_foldin_taupos2.json` (sensitivity, tau_pos=2.0).

## Verdict

**REJECTED at the decision level (precise null on the primary endpoint).**
The pre-registered coding rule returns INCONCLUSIVE (the U4-vs-U0 CI covers 0 from
above); substantively the primary contrast is a well-powered zero: validation tuning,
given the honest option to disable the novel components, turns the negative channel OFF
(alpha_minus = 0 in 4/5 seeds) and reduces U4 to the positive-only baseline, and every
fixed H6 update rule is significantly WORSE than U0 in the decision replay. The ranking
metric moves the other way (recency arms rank next positives significantly better) — a
clean within-dataset predictive/decision dissociation, but the H6 claim was about
decisions.

## Why this stage exists (recap)

H6 (2026-11-21) ended SPLIT: tuned dual-channel fold-in (U4) was the only positive
component, but only in the controlled Env-C; on KuaiRand-1K real logs (E4) fixed configs
did not transfer and tuned-U4 could not be honestly tuned (no true J on sparse logs).
KuaiRec `small_matrix` is fully observed (1,411 users x 3,327 items, one row per pair,
95.7% valid pair coverage), so every recommended item has a REAL observed outcome:
decision-level replay with real rewards, and an honest validation signal for U4 tuning.

Data audit corrections (Amendment 1, pre-run): the release's `big_matrix` is the SPARSE
log (13.4% coverage) — not usable; `small_matrix` is the fully-observed one. 182k rows
(3.9%) with missing response fields dropped. Labels (a priori): y=1 iff watch_ratio >=
1.0, y=0 iff < 0.5, middle band [0.5, 1.0) exposed-but-ambiguous (no channel, still
consumed, reward 0). Rates: 32.7% pos / 26.8% neg / 40.4% ambiguous.

## Protocol (as run)

GTS split 60/20/20 by global time (64-day range). iALS (d=16, alpha=10, lam=0.1,
n_iter=15) once per seed on train positives, frozen across arms. Arms U0 (positive-only),
U1 (+recency 0.2/day), U2 (signed), U3 (dual-channel fixed), U4 (U3 with (decay,
alpha_minus) tuned on the VALIDATION decision replay; grid decay {0,.05,.1,.2,.4}/day x
alpha_minus {0,.25,.5,1,2,4}). Primary: H=20 decision replay on the test window with
real observed outcomes, greedy cosine readout (Plan-1 value readout secondary), real
pair timestamps as the episode clock. Secondary: frozen-clock decision replay
(Amendment 2), next-positive ranking replay, predictive logistic diagnostic (300-user
subsample). 5 seeds x 1,411 users, paired bootstrap CI95.

## Results (main run, tau_pos = 1.0)

Oracle (hindsight top-20) J = 0.999; U0 captures 0.535 — headroom exists.

**Decision replay, real clock (PRIMARY), delta J vs U0 (paired CI95, n=1,411 users):**

| Arm | J | delta vs U0 | CI95 |
|---|---|---|---|
| U1 (recency) | 0.4465 | **-0.0884** | [-0.0947, -0.0825] |
| U2 (signed) | 0.4465 | **-0.0884** | [-0.0944, -0.0826] |
| U3 (dual fixed) | 0.4126 | **-0.1223** | [-0.1289, -0.1160] |
| U4 (dual tuned) | 0.5355 | **+0.0005** | [-0.0024, +0.0033] |
| Static (no updates) | 0.5345 | -0.0004 | [-0.0008, -0.0001] |
| Plan1 readout (U0) | 0.5349 | -0.0000 | [-0.0001, +0.0001] |

Per-seed deltas are sign-consistent for the fixed arms (U1: -0.058..-0.104; U3:
-0.094..-0.139) and sign-unstable for U4 (+0.003, -0.005, +0.010, -0.013, +0.008).

**Decision replay, frozen clock (Amendment 2 robustness):** U1 -0.0622, U2 -0.0550,
U3 -0.1224 (all significant); U4 +0.0051 [+0.0029, +0.0073] but per-seed
(+0.010, -0.007, +0.013, -0.003, +0.013) — 3/5 positive, sign-unstable. Removing the
time-compression artifact shrinks but does not flip the fixed-arm damage.

**Next-positive ranking (secondary):**

| Arm | R@10 | MRR@10 | medrank | delta R@10 vs U0 |
|---|---|---|---|---|
| U0 | 0.0201 | 0.0064 | 199 | — |
| U1 | 0.0495 | 0.0156 | 175 | **+0.0294** [+0.0285, +0.0303] |
| U2 | 0.0497 | 0.0157 | 176 | **+0.0296** [+0.0287, +0.0305] |
| U3 | 0.0491 | 0.0153 | 168 | **+0.0290** [+0.0281, +0.0299] |
| U4 | 0.0373 | 0.0119 | 187 | **+0.0172** [+0.0167, +0.0176] |

**Predictive diagnostic (300 users):** AUC 0.531 (U0) .. 0.586 (U2); logloss/ECE mixed,
no arm dominates. Consistent with H6's repeated predictive != decision finding.

**U4 validation selections:** (0.1, 0.25) on seed 0; (0.05, 0) on seeds 1-4 — validation
on real data disables the negative channel and keeps only light recency.

## Sensitivity (tau_pos = 2.0, "rewatched" as positive)

Positive rate drops to 4.7% (ambiguous band grows to 68.5%); oracle J = 0.693. The
pattern replicates: U1/U2 -0.0032 [-0.005, -0.002], U3 **-0.0127** [-0.015, -0.011]
(again the most harmful), U4 **+0.0004** [-0.0009, +0.0017] (null; validation again
selects alpha_minus = 0 in 5/5 seeds), Static == U0. Frozen clock: U4 +0.0015
[+0.0004, +0.0027], U3 -0.0121. Ranking again improves for recency arms (U1 +0.0070
R@10 [+0.0052, +0.0089]). The decision-level null and the negative channel's harm are
not artifacts of the label threshold.

## Interpretation

1. **The H6 update rules have no decision-level value on real fully-observed data.**
   Fixed recency costs -0.09 J, the fixed negative channel another -0.03 on top, and
   honest validation tuning can only avoid the damage by switching the novel components
   off (U4 -> U0). This mirrors E4 (KuaiRand) where fixed configs also failed to
   transfer, and closes the gap E4 could not: here tuning WAS honest (real validation
   rewards), and it still found nothing better than the paper's positive-only fold-in.
2. **The negative channel is the most harmful component** (-0.12 fixed), consistent with
   the Env-C mechanism: skip evidence has a short validity horizon and the real-data
   "skip" (watch_ratio < 0.5) is a weak, noisy signal; subtracting it moves u in noisy
   directions. The Env-C conditions for a positive effect (full confidence + strong
   preference drift) do not hold in this dataset.
3. **Predictive and decision metrics dissociate within one dataset.** Recency arms are
   2.5x better at ranking the user's actual next positive (R@10 0.049 vs 0.020) yet
   significantly worse in closed-loop decision replay. The ranking replay follows the
   user's real event stream (recency matches temporal contiguity of the next positive);
   the decision replay follows the POLICY's own choices, where erasing long history
   degrades the iALS posterior that the ranking relies on (H6's representation-bound
   ceiling: cos(u, theta) ~ 0, all effects live at the margin).
4. **Static == U0 and Plan1 == greedy**: no value from any within-episode state updating
   or from the paper's one-step lookahead on this dataset — the frozen root ranking is
   already the best available policy, and the headroom to the oracle (0.535 -> 0.999) is
   not closable by user-state update rules.

## Limitations

- Replay validity: logged outcomes reflect the logging policy's context (session
  position, co-watched items); treated as context-independent (standard replay
  assumption). Sequential context effects are not captured.
- The episode clock compresses ~13 test-window days into H=20 steps; the frozen-clock
  variant (Amendment 2) bounds the artifact's size (~0.03 J for U1) and does not change
  any conclusion.
- One row per pair: re-watch behavior (62% of the sparse big_matrix rows) is absent from
  small_matrix by construction; first-exposure responses only.
- 40% of events are exposed-but-ambiguous (watch_ratio in [0.5, 1)) and carry no channel
  signal; the tau_pos = 2.0 sensitivity bounds the labeling choice.
- Users/items are the KuaiRec fully-observed panel, not a random sample of Kuai users.

## Reproducibility

- Server (adrianna): `MFMDP_OUTPUT_ROOT=./outputs .venv/bin/python
  experiments/h6/run_kuairec_foldin.py --seeds 5 --tag full` (~32 min; sensitivity
  `--tau-pos 2.0 --tag taupos2`). Smoke: `--users 100 --seeds 2`.
- Tests: `.venv/bin/python -m pytest tests/` — 98 passed on the server (26 new E5 tests
  incl. ArmState==DynamicUserTracker equivalence, no-leakage, frozen-clock, ambiguous
  band, real-data schema).
- Viewer: `experiments/h6/show_kuairec.py outputs/h6/kuairec_foldin_full.json`.
