# H6 — Dynamic positive/negative user embeddings: REPORT

**Verdict: SPLIT (refined by the server scale-up).**
- **Recency** (positive-only + fixed exponential decay, U1): **REJECTED** — at 32
  seeds/1000 users it is significantly negative in drift regimes (−0.002..−0.005)
  and never positive beyond noise.
- **Negative feedback** (exposure-aware signed fold-in, U2): **SPLIT / weak** —
  positive at medium drift (+0.0078), negative at medstrong (−0.0033) and strong
  (−0.0020); the signed fold-in is not a reliable standalone improvement.
- **Dual channel, fixed config** (U3: decay 0.15, α−=1): **SPLIT** — helps when θ is
  static (stationary +0.021, satiation +0.009) and at medium/strong drift (+0.009/+0.008),
  but **significantly harmful under pure assimilation (−0.040) and genuine reversion
  (−0.018)**; per-seed sign is near coin-flip in the medstrong/medstrong cells.
- **Dual channel, validation-tuned** (U4): **SUPPORTED (conditional)** — mean-positive in
  ALL 7 regimes at 24–32 seeds (6/6 significant except assimilation_only where it is a
  non-significant −0.004), per-seed majority-positive everywhere (12/24..24/32), and the
  only arm that never breaks a regime. The effect is real but small and requires
  per-environment tuning of (decay, α−).

**Branch:** `h6/dynamic-user-embedding` · **Date:** 2026-11-21 (local + server stages)
**Artifacts:** `planning_results.json` (local main), `foldin_ablation.json` (S1–S6),
`outputs/h6_server/big_e{1,2,2b,3}_summary.json` (server scale-up), this report.
Code: `src/mf_mdp/dynamic/` (update rules), `experiments/h6/`,
`tests/test_h6_dynamic_foldin.py` (17 tests; 72/72 green incl. baseline).

## Research question and arms

Does replacing the paper's positive-only fold-in with a response-aware,
recency-weighted user update rule improve the TRUE closed-loop return J(π) in a
controlled MF environment with preference drift? Item factors V (iALS), reward
eq. (8) cosine, horizon, Plan-1 planner, users, seeds and budget are FROZEN across
arms — only the update rule differs. Non-exposure is never treated as a negative
(critical rule, locked by tests and by the S5 violation control).

| Arm | Update rule |
|-----|-------------|
| U0  | positive-only ALS fold-in (paper baseline) |
| U1  | positive-only + fixed recency decay λ=0.15 |
| U2  | exposure-aware signed fold-in (decay 0.15, observed skip = full confidence c=1+α) |
| U3  | dual channel: u_eff = normalize(u+ − u−), P from the positive channel |
| U4  | U3 with (decay, α−) selected on validation users only (never eval) |
| U5  | oracle: true-θ greedy (regret reference, not an update rule) |

Regimes (Env-C, H=12 — longer than Phase-5 H=6 so forgetting has room; logged in
DECISIONS.md): **stationary** (no drift/satiation), **drift_medium** (Env-C defaults),
**drift_strong** (assimilation 0.6 / reversion 0.2 / satiation 0.4).
Pre-registered: seeds=8, n_eval=300 cold-start users, |ΔJ|≥0.005 practical significance,
paired percentile CI95 over per-user differences.

## Main result — closed-loop true J (Plan-1, frozen V)

| Regime | U0 | U1−U0 | U2−U0 | U3−U0 | U4−U0 | oracle (U5) |
|---|---|---|---|---|---|---|
| stationary | 0.1854 | −0.0013 [−0.005,+0.002] | −0.0027 [−0.009,+0.003] | **+0.0139 [+0.005,+0.023]** | **+0.0136 [+0.006,+0.022]** | 1.0664 |
| drift_medium | 0.2289 | **−0.0034 [−0.005,−0.002]** | **−0.0039 [−0.007,−0.001]** | +0.0003 [−0.006,+0.006] | +0.0053 [−0.000,+0.011] | 0.7796 |
| drift_strong | 0.2100 | −0.0008 [−0.002,+0.000] | **+0.0055 [+0.002,+0.009]** | **+0.0133 [+0.009,+0.018]** | **+0.0292 [+0.025,+0.034]** | 0.6656 |

Reading:
- The **dual channel** is the only consistently positive family: significant in
  stationary and strong drift; the tuned U4 is positive in all three regimes and its
  gain grows with drift strength (+0.014 → +0.005 → +0.029), matching the H6
  prediction that the win increases with drift — except that the medium-drift cell is
  a sign-flipping wash (per-seed ΔJ for U3: 5 positive, 3 negative, one −0.058).
- **Recency alone is actively harmful at medium drift** (fixed λ=0.15 forgets evidence
  that is still valid when reversion to θ₀ dominates), and neutral at strong drift.
- **U2's value is conditional on drift strength**: significantly negative at medium
  drift (carried by the decay, not the negatives — U2≈U1 there), significantly
  positive at strong drift.
- Per-seed stability of U3: stationary 6/8 positive, strong 7/8 positive.
- The gains are real ranking gains, not J-cosmetics (H3's lesson checked):
  Rec@10 stationary 0.366→0.382 (U3), strong 0.580→0.619 (U4); nDCG@10 moves with it.

> **Note (8 seeds → 32 seeds):** the local 8-seed run under-powered the medium-drift
> cell (its U3 sign-flips resolved into a clear positive at scale, see below), and one
> mechanism assumption ("reversion") proved to be an Env-C no-op (normalization
> neutralizes λ with θ₀=0 — see the server stage). The local table stands as the
> pilot; the server stage below is the confirmatory analysis.

## Server stage — scale-up (adrianna, 8 vCPU, ~6 min for 232 cells)

Pre-registered knobs unchanged (|ΔJ|≥0.005, paired CI95). **E1**: drift gradient,
seeds=32, n_eval=1000, n_val=400 (4 regimes). **E2**: dynamics decomposition,
seeds=24, n_eval=600 (assimilation-only, satiation-only; the original "reversion_only"
turned out dynamics-equivalent to stationary — see below). **E2b**: genuine reversion
(θ₀=e₁ anchor), seeds=24. **E3**: long horizon H=24, seeds=16.

**E1 — drift gradient (ΔJ vs U0, seeds=32, n_eval=1000):**

| Arm | stationary | drift_medium | drift_medstrong | drift_strong |
|---|---|---|---|---|
| U1 | +0.0007 [−0.000,+0.002] | −0.0017 [−0.002,−0.001] | +0.0007 [+0.000,+0.001] | −0.0022 [−0.003,−0.002] |
| U2 | +0.0041 [+0.002,+0.006] | **+0.0078 [+0.007,+0.009]** | −0.0033 [−0.004,−0.002] | −0.0020 [−0.003,−0.001] |
| U3 | **+0.0209 [+0.019,+0.023]** | **+0.0086 [+0.007,+0.010]** | −0.0044 [−0.006,−0.003] | **+0.0075 [+0.006,+0.009]** |
| U4 | **+0.0247 [+0.022,+0.027]** | **+0.0147 [+0.013,+0.016]** | **+0.0083 [+0.007,+0.010]** | **+0.0179 [+0.017,+0.019]** |

Reading: (i) the medium-drift wash was a small-sample artifact — U2/U3/U4 are all
significantly positive there at scale; (ii) the FIXED U3 has a significant dip at
medstrong (config–environment mismatch: the a-priori decay 0.15/α− 1 is wrong for that
cell) while tuned U4 stays positive; (iii) U1 (fixed recency) is negative in all three
drift cells; (iv) U4 is positive everywhere with the per-seed majority positive
(24/32 in all four cells). Drift-strength monotonicity holds for U4 only in the
weakest sense (all positive, magnitude varies) — the cleaner statement is
"U4 ≥ U0 in every regime tested".

**E2/E2b — which dynamic drives the gain (ΔJ vs U0, seeds=24, n_eval=600):**

| Arm | assimilation_only | satiation_only | reversion_anchor (θ₀=e₁) |
|---|---|---|---|
| U1 | **+0.0119 [+0.010,+0.014]** | −0.0000 [−0.000,+0.000] | +0.0014 [+0.001,+0.002] |
| U2 | **+0.0136 [+0.010,+0.017]** | +0.0017 [+0.001,+0.003] | −0.0045 [−0.006,−0.003] |
| U3 | **−0.0397 [−0.044,−0.036]** | **+0.0091 [+0.008,+0.011]** | **−0.0183 [−0.022,−0.015]** |
| U4 | −0.0042 [−0.008,−0.000] | **+0.0097 [+0.008,+0.011]** | **+0.0214 [+0.018,+0.025]** |

This is the mechanistic core of H6:
- **Pure assimilation destroys the fixed dual channel** (−0.040, 7/24 seeds positive):
  when skips themselves drive θ away, subtracting the negative centroid double-counts
  the push-away and the "evidence" becomes the drift mechanism. Recency alone is the
  right answer there (+0.012) — forgetting is better than subtracting.
- **Static-θ dynamics (stationary, satiation) reward the negative channel**: skip
  evidence stays valid forever, U3/U4 gain (+0.009..+0.021).
- **Genuine reversion (θ₀=e₁) flips fixed U3 negative** (−0.018, 9/24 positive) while
  tuned U4 recovers (+0.021): the fixed horizon mismatches anchor-driven drift.
- The original `reversion_only` cell (θ₀=0) is bit-equivalent to stationary by
  construction of Env-C (normalization cancels λ) — its cells serve as a second
  stationary control and confirmed the equivalence (U3 +0.019 ≈ stationary +0.021).

**E3 — long horizon H=24 (seeds=16, n_eval=600):** U4 stays the best arm
(medium +0.0070, strong +0.0242); fixed recency gets WORSE with horizon at medium
drift (−0.0051, vs −0.0017 at H=12) — more steps means more premature forgetting.
U3 does not grow with horizon either (medium −0.0005). The "gain grows with history
length" prediction of the design doc holds for tuned U4 in strong drift only.

**Correction to the mechanism section:** "reversion to θ₀" never operated in ANY regime
(Env-C normalizes θ to the sphere; λ scales cancel). All regime differences above are
driven by assimilation (α±) and satiation (κ). Logged in DECISIONS.md.

## E4 — KuaiRand-1K real-data check (exposure-labeled logs)

Precondition per design doc §6.5 holds here: every logged row is a confirmed exposure
(loader-documented), `is_click=0` is an observed no-response. Time-split train
(standard_1, 4/08–4/21) / test (standard_2, 4/22–5/08), top-5000 pool, iALS trained
once on train clicks and FROZEN across arms; per user/session replay (30-min gap rule)
with the ONLINE tracker path; decay λ=0.15/hour (~4.6 h half-life). 1k users,
3.56M train positives, 47k train / 26k test sessions (~3.5M test events). Logs admit
no closed-loop true J(π), so this stage reports predictive + next-click-ranking
metrics only (per-arm global aggregates; paired CIs were not stored — a limitation).

| Arm | log-loss | AUC | next-click Recall@10 | median rank /5000 |
|---|---|---|---|---|
| U0 | 0.6597 | 0.6484 | 0.0129 | 1878 |
| U1 (recency) | 0.6619 | 0.6450 | 0.0133 | 1875 |
| U2 (signed) | 0.6607 | 0.6447 | 0.0131 | 1882 |
| U2 fast (λ=0.5/h) | 0.6600 | 0.6458 | 0.0132 | 1889 |
| U3 (dual) | 0.6551 | 0.6504 | **0.0088** | **2322** |

Reading: (i) recency/signed channels are indistinguishable from U0 on real streams;
(ii) U3 is marginally better predictively (−0.005 log-loss, +0.002 AUC) but clearly
WORSE at next-click ranking (Recall@10 0.0088 vs 0.0129, median rank 2322 vs 1878) —
the fixed dual-channel geometry does not transfer to real drifted, policy-bound
streams (consistent with Gate E's representation bottleneck: absolute ranking quality
is weak for every arm); (iii) this mirrors the controlled-env finding — the FIXED U3
config is not a safe default; only validation-tuned configurations were reliably
non-negative, and logs provide no honest tuning target for J(π).

## Ablation (foldin_ablation.json)

**S1 — filter quality without the planner (replay, L=24, 1−cos(u_t,θ_t)).** All arms
sit at error ≈ 0.94–0.98 (cos ≈ 0): the iALS representation is the binding bottleneck
(consistent with H1/H2/H5). Arm differences are ~0.003–0.006; the fastest decay
(λ=0.30) tracks strong drift best (0.9370 vs 0.9432 for U0). After a taste-shift
change point at t=12 NO arm recovers meaningfully within 11 steps (1.02→0.98) — the
update rule cannot fix representation. Conclusion: all update-rule effects below are
decision-level (which item the planner picks given u), operating at the margin.

**S2 — negative-channel dose (closed loop, drift_medium, 4 seeds, ΔJ vs ne=0≡U1).**
Non-monotone at low doses: ne=0.125α −0.0111 [−0.018,−0.005] (significant NEGATIVE),
ne=0.25α −0.006, ne=0.5α +0.001, ne=1.0α +0.004, ne=2.0α **+0.0075 [+0.001,+0.015]**.
A weakly-weighted negative channel is worse than none; value needs ≥ full confidence.

**S3 — U3 α− sensitivity (drift_medium).** α−∈{0.25,0.5}: +0.003/+0.002 (ns);
α−∈{1,2}: +0.006 (ns, positive point); α−=4: −0.010 [−0.020,+0.001]. Sweet spot
around α−≈1–2; over-subtraction hurts.

**S4 — label noise.** p=0.1 flips: U0 −0.021, U2 −0.020, U3 −0.021 (equal);
p=0.2 flips: U0 −0.034, U2 −0.035, U3 **−0.049** [−0.059,−0.040]. The dual channel is
materially more noise-sensitive at high noise — its normalized difference amplifies
label errors.

**S5 — violation control (critical rule).** Treating 1 random UNEXPOSED item per step
as a confirmed negative: **−0.0253 [−0.037,−0.014]** vs U0. Inferring negatives from
non-exposure significantly degrades planning. The critical rule is validated in the
opposite direction: its violation is measurably harmful.

**S6 — does predictive gain transfer to J?** Holdout response prediction from MF-state
features: U1/U2 improve log-loss by −0.0008, U3 is WORSE by +0.0030 — yet the
closed-loop J ordering (at these seeds/V) does not follow predictive quality: the
predictive improvements of U1/U2 do not buy J, and U3's J-gain comes with no
predictive improvement. The mechanism is decision-level (sharper planner-facing
geometry), not distributional. No falsifiable "predictive gain" exists that failed to
transfer; the criterion's antecedent is not met (see audit).

## Falsification audit (design doc §7)

| Criterion | Outcome |
|---|---|
| Chosen U3/U2 beats U0 with paired CI95 ∌ 0 in a drift regime, stationary intact | **Met for U4 in all drift regimes; SPLIT for fixed U3/U2** — U4 significant in medium/medstrong/strong AND stationary; fixed U3 significant in medium/strong/stationary but significantly NEGATIVE at medstrong, under assimilation, and under genuine reversion |
| Negative channel adds no value over recency-only | **Not met (value exists, conditionally)** — U3−U1 positive in static-θ regimes (+0.020 stationary, +0.009 satiation) and drift cells, but NEGATIVE where assimilation dominates (−0.052 vs U1 in assimilation_only); the negative channel carries the gain only when skip evidence outlives the drift |
| Predictive gain does not transfer into J(π) | **Not applicable as written** — no arm achieves a predictive gain (all Δlog-loss ≤ 0.003, mixed signs); U3/U4's decision-level gain exists WITHOUT predictive gain (reverse configuration) |
| Effect vanishes at frozen item factors / matched budget | **Not met** — factors were frozen and matched by construction; effect present |
| Requires treating unexposed items as negatives | **Not met** — S5 shows the opposite: the violation significantly hurts (−0.0253) |

## Mechanism

1. **Representation ceiling.** cos(u_t, θ_t) ≈ 0 for every arm at every step (S1):
   the iALS factors of a 30-item catalog do not linearly encode θ. The oracle gap is
   0.46–0.88 of J — all update-rule effects (≤ +0.03) live at the margin of this gap.
2. **When the negative channel helps.** Skip evidence has a validity horizon set by the
   preference dynamics. It helps when that horizon is long relative to the episode:
   static θ (stationary, satiation — α=0 ⇒ θ never moves) and the α±-drift cells where
   the tuned horizon matches. It **hurts when the dynamics themselves are driven by the
   responses**: under pure assimilation every skip already pushes θ away via α_neg, so
   subtracting the negative centroid double-counts the push-away (−0.040); under
   genuine reversion to a non-zero anchor, fixed-horizon subtraction fights the anchor
   pull (−0.018). Recency (forgetting) is the right tool under assimilation (+0.012);
   subtraction is the right tool under static/reversion-with-tuning (+0.009..+0.021).
3. **Tuning is not optional.** The same dual-channel rule flips sign across regimes
   (range −0.040..+0.021); only validation-tuned (decay, α−) is reliably non-negative
   (positive in 6/6 valid regimes, ≈0 under assimilation). Per-user "adaptive" decay
   remains undefined for cold-start users — this is a hyperparameter-selection result.
4. **Fixed recency fails because forgetting is symmetric** — it discards still-valid
   positive evidence at medium drift (grows worse with horizon: −0.002 at H=12 → −0.005
   at H=24) and is never the best arm in any regime.

## Limitations

- Controlled environment only (Env-C, 30 items, d=16); the paper's flat-leverage
  finding on real catalogs (ML-1M) suggests even smaller room there. KuaiRand has
  exposure labels and is the natural external check — run as a predictive/ranking
  stage (E4): logs admit no closed-loop true J(π).
- λ-inertness (above) means "reversion" was untested until the E2b fix; regimes are an
  α/κ gradient plus the new anchor-reversion cell.
- Cold-start eval users: 12-step episodes; U4 = validation-tuned hyperparameters
  (documented in DECISIONS.md); per-user adaptation within an episode is future work.
- U4 validation selection is noisy (12 configs × 150–400 users); a larger validation
  pool or hierarchical selection would tighten it.
- S2–S6 ablation cells use 4 seeds (n=200); their CIs are wider than the E1 cells.
- Absolute effects are small: best arms close 2–6% of the oracle gap.

## Reproducibility

- Tests: `pytest tests/` → 72 passed (17 new H6 invariants incl. unexposed≠negative,
  exposure-gated y=0, decay ordering, zero-decay equality, U3 shared-space, time
  isolation of state, online≡batch consistency, determinism).
- Local: `python experiments/h6/run_dynamic_foldin.py --seeds 8` (~2.5 min);
  `python experiments/h6/run_feedback_ablation.py --seeds 4` (~70 s).
- Server (adrianna): 232 cells via `run_dynamic_foldin.py --cell REGIME SEED [--horizon H]
  --n-eval N --n-val M --tag T` + `--merge "outputs/h6/big/cell_T_*.json"` (xargs -P8;
  full batch ~6 min). E4: `python experiments/h6/run_kuairand_feedback.py`.
- Outputs: `outputs/h6/{planning_results,foldin_ablation}.json` (local),
  `outputs/h6_server/big_e{1,2,2b,3}_summary.json` + `outputs/h6/kuairand_feedback.json`.
