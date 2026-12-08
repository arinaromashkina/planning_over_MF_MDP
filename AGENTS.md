# AGENTS.md — planning_over_MF_MDP

Guidance for AI agents working in this repository. Read before modifying the project.

## Mission

Reproduce, then extend, **"Planning over Matrix-Factorization MDPs for Candidate Generation"**
(arXiv:2607.02115v2). The extension direction chosen by the owner: **learned reward models and
learned value models** on top of the MF-MDP (paper §5 future work: "learn ... values from logs",
"use a sequence model as a value function inside the MF-MDP"). Full brief:
`../Beyond_Optimistic_Planning_Full_Research_Prompt.md` (phases, RQs, infra, standards).

Do not jump ahead of Phase 1: the reproduction must exist and be tested before reward/value
models are evaluated against it.

## Paper ground truth (verified against 2607.02115v2.pdf)

- State `s = (P, u)`, `P = A^{-1}`, per-user `A = lam*I + sum_{i in I} c_i v_i v_i^T` (all catalog
  items; unobserved contribute baseline confidence), `b = sum_{i in H} c_i v_i`, `u = A^{-1} b`.
- Optimistic transition (unit-confidence positive fold-in), `z = P v`, `l = v' P v`:
  `P+ = P - z z' / (1+l)`, `u+ = u + z (1 - u'v) / (1+l)`; self-shift `Delta_s = l/(1+l) (1 - u'v)`.
- Reward, eq. (8): `r(s,a) = sim(u, v_a) + eta * 1/(1 + |Delta_s(a)|)`, trajectory reward
  `R(tau) = sum_k gamma^k r(s_k, a_k)`. sim is dot or cosine; all planner gains use cosine.
- UCT, eq. (10): `Q(s,a) + c_uct * sqrt(log N(s) * (2 + cos(u_s, v_a)) / (N(s,a)+1))`.
- MCTS: ANN top-`l` expansion near current `u`, closed-form leaf value, discounted
  return-to-go backprop. Readout: best trajectory by backed-up Q (Fig. 1b).
- Not reported in the paper (we choose + document, see docs/DECISIONS.md): MF hyperparameters,
  LLN n, gamma, eta, c_uct, expansion width, #simulations, leaf rho definition.

## Architecture

- `src/mf_mdp/mf.py` — iALS training + user fold-in (uses the all-items precision convention).
- `src/mf_mdp/mdp.py` — `MFState`, closed-form transition, reward, similarities. Match paper notation.
- `src/mf_mdp/planning/` — `static`, `plan1`, `mcts`. Candidate generation is exact top-l by
  cosine (catalogs here are <= ~5k; a real ANN index is unnecessary and would add a dependency).
- `src/mf_mdp/evaluation/metrics.py` — Recall@K, nDCG@K.
- `experiments/run_reproduction.py` — CLI entrypoint writing metrics to `outputs/`.
- `tests/` — math tests compare closed forms against direct recomputation. Keep them green.

## Conventions

- Python 3.11, NumPy core, no heavy deps for the reproduction. Type hints on public functions.
- English everywhere. Match the paper's symbols (A, P, u, v, l, Delta_s) in code.
- Never invent paper-reported values; log every assumption in docs/DECISIONS.md.
- No datasets/checkpoints/outputs/logs in git (`.gitignore` covers them).
- One codebase, local Mac = development, remote L4 server = compute (docs/INFRASTRUCTURE.md).

## Research branches (hypothesis lines beyond Phase 5)

Branch `h6/dynamic-user-embedding` (worktree `../planning_over_MF_MDP_h6`): dynamic
user-embedding update rules on top of the frozen MF-MDP — response-aware (exposure-level
y=0), recency-weighted, and dual positive/negative channel fold-ins replacing the paper's
positive-only fold-in. Arms U0–U5, closed-loop true J(π) in Env-C (H=12/24; stationary /
drift_medium / drift_medstrong / drift_strong + decomposition regimes), Plan-1 frozen,
factors frozen per cell, paired CI95 over users. **H6 SPLIT → refined by server scale-up**
(2026-11-21, 232 cells on adrianna): recency-alone REJECTED (sig negative in drift cells,
worse with horizon); signed fold-in SPLIT/weak; FIXED dual-channel SPLIT — helps under
static θ (+0.021 stationary, +0.009 satiation) and α/κ-drift (+0.009 medium/strong) but
significantly harmful under pure assimilation (−0.040) and anchor-reversion (−0.018);
**validation-tuned dual-channel (U4) SUPPORTED-conditional** — significantly positive in
6/6 valid regimes (24–32 seeds, n_eval 600–1000), ≈0 under assimilation, never breaks a
regime. Critical rule validated by violation control (unexposed-as-negatives −0.0253).
Correction found at scale: Env-C λ-reversion is a no-op (sphere normalization) — all
regimes are α/κ gradients; genuine reversion needs a non-zero θ₀ anchor (`reversion_anchor`).
Representation-bound ceiling (cos(u,θ)≈0). New code: `src/mf_mdp/dynamic/` (update rules
+ online/batch-consistent tracker), `experiments/h6/` (incl. per-cell server mode + merge
+ KuaiRand exposure-labeled replay), `tests/test_h6_dynamic_foldin.py`; existing modules
untouched. Full report: `outputs/h6/REPORT.md`; server summaries `outputs/h6_server/`.

**E5 (2026-12-05, KuaiRec fully-observed decision replay):** external validation of U4
on real data with REAL observed outcomes (KuaiRec `small_matrix`, 1411×3327, 95.7%
pair coverage; protocol `docs/H6_KUAIREC_PROTOCOL.md`, pre-registered + 2 amendments).
5 seeds × 1411 users, GTS 60/20/20, frozen iALS, H=20 decision replay + ranking replay.
**Verdict: REJECTED at the decision level** — U4 +0.0005 [−0.002,+0.003] (precise null;
validation disables the negative channel, α₋=0 in 4/5 seeds), fixed U1/U2/U3
significantly harmful (−0.088/−0.088/−0.122 J), Static ≡ U0; ranking dissociates
(recency arms +0.029 R@10, predictive ≠ decision); sensitivity τ_pos=2.0 replicates.
The Env-C U4 gain does NOT transfer to real fully-observed data. New code:
`src/mf_mdp/data/kuairec.py`, `experiments/h6/run_kuairec_foldin.py` (+ `show_kuairec.py`),
`tests/test_h6_kuairec.py` (26 tests; suite 98 green on adrianna). Report:
`outputs/h6/REPORT_KUAIREC.md`; artifacts `outputs/h6/kuairec_foldin_{full,taupos2}.json`.
(Sibling lines h1–h5 live on their own branches and are not part of this tree; note
`src/mf_mdp/data/` is git-ignored here and was copied from the main checkout so the
baseline suite collects — force-track it if this branch is ever merged.)

Branch `h11/value-alignment` (same worktree, on top of the uncommitted E5 tree):
value alignment of the MF-MDP planner — direct measurement of the internal value's
(eq. 8) agreement with REALIZED outcomes, and the decision value of aligning it.
Design: `../docs/H11_VALUE_ALIGNMENT_DESIGN.md` (workspace root; pre-registered
2026-12-05 + Amendment 1: LLN tail=100 — with tail=H the replay J is
order-independent and all readouts coincide). Testbeds: KuaiRec GTS (E5 protocol,
5 seeds x 1411 users) + LLN (leave-last-100, user-split calibration), ML-1M LLN
ranking level, Env-C exact alignment (Gauss-Hermite vs true E[r]). Readouts on the
fixed U0 state: Static/greedy/Plan-1/Plan-K (masked MCTS == planners.planK_topk
under a full mask, test-locked)/Aligned (val-fitted logistic on MF components)/
Popularity/Oracle. **Verdicts (2026-12-06):** H11-simple REJECTED (ML-1M cos AUC
0.857 with zero planning gain); H11b REJECTED on both protocols (aligned - greedy
= -0.012 GTS / -0.069 LLN — val-fitted calibration on MF features does not
transfer, temporal drift + no user generalization); **H10 gate FAIL on both
protocols -> GRPO line closed pre-registered**; lookahead (Plan-1/Plan-K) never
beats greedy updating on any of the 4 testbeds; state updates alone help only
under LLN (+0.0070 [+0.0051, +0.0092]); eq. (8) value is significantly WORSE
aligned than its own cosine component, monotonically in eta (paired AUC deltas,
ML-1M); popularity prior beats greedy only under GTS (+0.0157) and is static
(not planning-amplifiable). Unifying two-factor model: planning gain requires
BOTH outcome-aligned value AND value-relevant transition leverage — no available
regime has both. New code: `src/mf_mdp/alignment/` (metrics/masked_mcts/ranker),
`experiments/h11/`, `tests/test_h11_alignment.py` (12; suite 110/110). Full
report: `outputs/h11/REPORT.md`.

Branch `h12/pool-vs-search-budget` (same worktree, on top of h11): compute-budget
allocation between the candidate PROPOSER and the SEARCH — is the H3 pool effect a
decision-level effect, and does search budget buy real outcomes? Design:
`../docs/H12_POOL_VS_SEARCH_BUDGET_DESIGN.md` (pre-registered 2026-12-06 +
Amendments 2-4: LLN pool M < tail, reduced MCTS matrix, episode-length artifact of
M < H pools, E12-C reduced scope). SASRec proposer trained on KuaiRec positives
(h3-wt torch module): valid R@10 0.313 (LLN) / 0.071 (GTS) vs MF 0.008 / 0.006.
Pools {full, sasrec@M, mf@M, union@M, pop@M, rand@M} x readouts {greedy, Plan-1,
Plan-K nsim 25/100} on the H11 replay (LLN 5 seeds x 472 users, GTS 2 seeds x
1411). **Verdicts (2026-12-06):** H12a REJECTED — SASRec pools significantly HURT
real-outcome J on both protocols (up to -0.085 GTS, dose-dependent) despite the
40x better next-item ranker (the H3 +55% R@10 effect is a ranking-proxy
phenomenon, not decision quality — 5th predictive!=decision case); mf pools ==
full exactly, union <= best single pool (no complementarity), pop helps only GTS
(+0.026). H12b SUPPORTED (strong form): Plan-K == greedy paired (-0.001 LLN /
+0.0002 GTS) at 372-443 ms/pick vs 0.02 ms (x18000-22000), nsim 25 == 100 — the
real-data budget frontier is flat. H12c SUPPORTED: in Env-C (d/n = 16/30 ~ 0.5
leverage) Plan-K beats greedy significantly in both cells (stationary +0.034
[+0.022, +0.045], drift_strong +0.060 [+0.030, +0.085]), monotone in budget,
Plan-1 ns — search value is depth, and the boundary is transition LEVERAGE
(d vs n_items): search pays at d/n ~ 0.5, never at d/n ~ 0.005. This refines the
H11 two-factor model (leverage primary). New code: `experiments/h12/`,
`tests/test_h12_pool_budget.py` (4; suite 114/114). Full report:
`outputs/h12/REPORT.md`.

Branch `h13/leverage-restoration` (same worktree, on top of h12): the LEVERAGE
law of MF-MDP planning and its restoration by action-space compression. Design:
`../docs/H13_LEVERAGE_RESTORATION_DESIGN.md` (pre-registered 2026-12-06 +
Amendment 1: vectorized cluster MCTS — batched Sherman-Morrison, test-locked
identical to paper fold_in; nsim budget {50,100}). **Verdicts (2026-12-08):**
(1) E13-0 gate PASS — strong cluster-level assimilation in KuaiRec (+0.56 [CI
excludes 0], LLN; GTS weaker/unstable), Env-C control validates the measurement;
(2) E13-1 SUPPORTED — planning gain DeltaJ(d/n) is a plateau-to-collapse law:
significant to d/n = 0.016, collapse at 0.005 — exactly the real-catalog point
(KuaiRec 0.0048 dead zone, ML-1M 0.0173 edge), measured tau == d/n; (3) E13-2
SUPPORTED — cluster-level Plan-K (k-means centroids as meta-items, true MF-MDP
over K clusters, fixed within-cluster retrieval) significantly beats
cluster-static in 5/6 cells on real-outcome replay (LLN +0.017/+0.011 @K50/100;
GTS +0.040/+0.022/+0.008, monotone in d/K) WHERE ITEM-LEVEL LOOKAHEAD IS EXACTLY
ZERO — causal confirmation that leverage governs lookahead value; the gain is
DEPTH (plank-greedy +0.018..+0.041), reactive state-following is ~0/negative, and
the cluster signal is dominated by the popularity prior (pop_cluster +0.14..+0.15);
absolute quality of cluster policies < item-greedy (mechanism validation, not a
prod method; hybrid = future work). H13c SPLIT. New code:
`src/mf_mdp/cluster/{kmeans,cluster_mcts}.py`, `experiments/h13/`,
`tests/test_h13_cluster_mdp.py` (6; suite 120/120). Full report:
`outputs/h13/REPORT.md`.
