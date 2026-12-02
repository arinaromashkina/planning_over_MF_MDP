# MEMORY.md

## Repository publication scope (2026-12-02)

The owner requested committing and pushing all H9/H10 code, tests, documentation
and conclusions on `h9/self-loop-transitions`. Final local suite: 107 passed.
Raw datasets, checkpoints, outputs and logs remain git-ignored; checked numerical
summaries and limitations are in the execution documents and hypothesis report.
The uncommitted/base-revision notes below describe launch-time snapshots; use Git
history for the subsequent publication commit.

## Current objective

H10 budget-aware adaptive MCTS COMPLETE on adrianna. User requested implementing
the ReCache-inspired multi-budget scheduler and launching it on the server.

- Run `run_20261202T104657Z`, started 2026-12-02 13:46:57 Europe/Moscow.
- Separate source/environment: `/root/work/mf-mdp-h10`; tmux
  `h10_run_20261202T104657Z`; two workers, one BLAS thread each.
- Status `outputs/h10/run_20261202T104657Z/experiment/status.json`; log
  `logs/run_20261202T104657Z.log`; launcher writes run-root `exit_code`.
- Protocol `docs/H10_BUDGET_ADAPTIVE_MCTS.md`, execution `docs/H10_EXECUTION.md`.
- One budget-conditioned scheduler per seed, REINFORCE with leave-one-out
  baseline, sequential Gumbel-Top-1 action/cutoff selection. Frozen learned
  V_logging leaf. Budget counts ALL transition calls, including revisits;
  unique nodes and overhead reported separately. No free rollouts.
- 5 seeds; 64 train / 3 validation / 8 unseen test catalogs; budgets 8,16,24,32,
  48,64 (24/48 unseen in training). UCT, uniform, budget-blind, untrained controls,
  exact DP oracle and high-budget UCT. Known-model Env-S only, not MF/real users.
- Local and remote full suites: 107 passed, including 30 new H10 tests.
  Server 6-budget x 8-policy smoke completed, exit 0; artifacts and hashes verified.
- Completed 5/5 seeds in 472.53 s, launcher exit 0. All artifacts downloaded.
  Recomputed 1,920 policy tables; source hashes, budget counters, returns,
  checkpoints and bootstrap aggregate verified (`verification.json` in run root).
- Verdict: INCONCLUSIVE. Primary learned-minus-UCT J +0.006793, CI95
  [-0.022069, +0.035826]. Budget-blind contrast +0.008364 [-0.004179,+0.022768];
  untrained contrast +0.007173 [-0.007644,+0.022897]. No proven benefit.
- B=8 trend +0.037421; B=32/64 mean differences negative; all per-budget CIs
  include zero. Scheduler allocates deeper but costs 1.8-2.2x mean latency in
  this cheap simulator. Greedy J=.790382, high-UCT=.924086, DP=.981084.
- Preserve the negative/inconclusive finding; do not claim MF transfer or speedup.
  Local artifacts: `outputs/h10/run_20261202T104657Z/`.
- Original H9 working-tree edits preserved. No commit/push. Base ec35fb1;
  actual Python hashes saved in run config, protocol snapshot in run root.

## Previous H9 MF objective (last detailed record)

H9 learned-MF ablation COMPLETE on branch `h9/self-loop-transitions`.
Started on adrianna at 2026-12-02 13:22:12 Europe/Moscow (10:22:12 UTC).

- Run: `run_20261202T102212Z`; tmux: `h9_mf_run_20261202T102212Z`.
- Server directory: `/root/work/mf-mdp-h9` (isolated Python 3.11.18 venv).
- Status: `outputs/h9_mf/run_20261202T102212Z/ablation/status.json`.
- Completion verified: 30/30 cells in 1,123.1 s (18 min 43 s), exit code 0.
  Downloaded all results; checked 570 return arrays and recomputed all 72
  contrast means. Source and launch-time protocol hashes match.
- Log: `logs/h9_mf_run_20261202T102212Z.log`; per-cell statuses and checkpoints
  live under the ablation directory. Final `planning_results.json` and `REPORT.md`
  are produced only after all cells finish; launcher writes `exit_code` on exit.
- 30 cells: 5 seeds x 3 true Env-C skip regimes x 2 response offsets. Each cell
  trains iALS on 2,000 users, validates on 400 and evaluates on 200 paired users.
- 19 policies/cell: 4 transition arms x {exact depth2, MCTS depth2 200 sims} x
  {logged quality proxy, privileged true item quality}, two greedy references,
  and a privileged true-model depth2 reference (not full-horizon optimum).
- Important audit: raw historical skip `alpha_w=-0.5*alpha` yields indefinite
  precision for ~99% of inspected proposals. It is not a valid primary baseline.
  The new S0 adds positive precision for negative feedback; S1 is identity, S2
  is an explicit MF-space decay heuristic, plus positive-on-skip control.
  All arms share one real-history observer, learned heads, reward and candidates.
- All 77 tests passed. A 3-regime x 19-policy smoke passed; finite returns,
  zero repeats and all output files checked. Restored source data modules from
  the server and anchored data ignore/sync rules; previous import blocker fixed.
- Frozen protocol: `docs/H9_MF_EXECUTION.md`; a launch-time copy is saved as
  `outputs/h9_mf/run_20261202T102212Z/PROTOCOL.md`. Source changes uncommitted,
  SHA256s stored in config. Four worker processes, one BLAS thread each.
- No real-data OPE or cooldown claim. Check status and exit code before reporting
  other runs as complete; this run has been verified.
- MF result: no demonstrated advantage of S1 identity over the repaired negative
  baseline: all 24 paired CI95s include zero (point estimates -0.00330 to +0.00261).
  S1 beats positive-on-skip control in 18/24 unadjusted CI95 comparisons; the other
  6 intervals include zero. The MF decay heuristic has 0/24 nonzero CI95s.
  Conclusion: distinguishing skips from clicks helps versus a misspecified
  control; extra benefit of identity over valid negative evidence is unproven.
  These are exploratory synthetic depth-2 results, not equivalence proof.
- The historical precision problem reproduced in the full run: 92.24%-99.90%
  invalid raw skip proposals across training cells. Do not equate the repaired
  baseline with the old implementation or attribute its bug to H9's benefit.

## Previous objective (completed H9 Env-S)

H9 controlled Env-S mechanism ablation COMPLETE on branch `h9/self-loop-transitions`.
Started on adrianna at 2026-12-02 12:37:55 Europe/Moscow (09:37:55 UTC).

- Run: `run_20261202T093755Z`; tmux: `h9_run_20261202T093755Z`.
- Server directory: `/root/work/mf-mdp-h9` (isolated Python 3.11.18 venv).
- Status: `outputs/h9/run_20261202T093755Z/ablation/status.json`.
- Completed: 30/30 cells in 279.6 s, launcher exit code 0; downloaded and verified.
- Log: `logs/run_20261202T093755Z.log`; final report:
  `outputs/h9/run_20261202T093755Z/ablation/REPORT.md`.
- 30 cells: 5 seeds x 3 response offsets x 2 drift regimes; 1,000 MCTS
  simulations per decision, 2,000 paired users per seed, 4 workers.
- Gate A passed: identity skip already exists in Env-S. S0=S1; compare a
  transition-only forced-positive control, time drift and exact DP oracle.
  Learned MF generalization and cooldown S3 are not evaluated by this run.
- Result: already implemented in Env-S, not a new improvement over S0. At low
  response/no drift, S1 minus forced-positive control is +0.10883, paired CI95
  [0.08763, 0.12882]; exact policy-value delta +0.10591. At default response,
  modeling true drift at the fixed MCTS budget lowers J vs S0 by -0.02886,
  CI95 [-0.04408, -0.01477]. Cause not isolated; do not claim drift is useless.
  These are exploratory synthetic comparisons, without multiplicity adjustment.
- Preflight: 34 targeted tests passed; end-to-end smoke completed (2 cells).
  Full suite blocked by pre-existing missing `src/mf_mdp/data` package.
- Protocol: `docs/H9_EXECUTION.md`. Source changes are uncommitted; run config
  records SHA256 source hashes. Base revision: `ec35fb158547234f9e1e80778d9a6988045ac54f`.
- SSH works with BatchMode key authentication. The old unreachable note below
  is historical. This run's completed status and zero exit code were checked.

## Previous objective (historical Phase 5 context)

Phase 5 (stochastic world model for sequential recommendation) on branch
`phase5/stochastic-world-model`. Prompt: `../Phase5.md`. Hypotheses/plan:
`docs/PHASE5_HYPOTHESES.md`, `docs/PHASE5_EXPERIMENT_PLAN.md` (frozen protocol).

## Status (updated 2026-11-12)

- Gate A done: audit + literature review + hypotheses + formal problem + positioning.
- Gate B done: Env-S (12-state discrete, exact DP oracle); greedy != DP; MCTS converges
  (residual = near-ties). DP oracle bug (assimilation failure) found via MCTS, fixed.
- Gate C/D done for Env-S: response model AUC 0.75; **H1 SUPPORTED in Env-S**:
  stochastic-optimistic = +0.122 CI95 [0.115, 0.129]; oracle regret 0.006. H3: only
  full-horizon planning reaches oracle; model accuracy not binding (250-3000 traj).
- Env-C (MF-flavored) done: **H1 NOT supported there** — stochastic ≈ optimistic
  (-0.004); planning > greedy_mf by +0.041 (underpowered); all MF planners far below
  true-θ greedy (0.685) — representation-bound. Contrast isolates state quality as the
  binding requirement.
- Gate E (KuaiRand-1K) first part done: loader + sessionization (30-min gap, documented),
  chronological split, response models. wr80-on-clicks AUC 0.839/ECE 0.043 (transfers to
  randomized exposure: 0.826); click AUC 0.607 but ECE 0.234 (temporal drift) and random-
  subset AUC 0.515 (policy-bound). Selection bias in standard logs confirmed by random file.
- Server NOT needed so far (all CPU-scale); KuaiRand full-scale work may need it.
  NOTE: server SSH unreachable from the Mac since ~14:00 (user informed).

## Next steps

1. KuaiRand-1K inspection (fields, exposure semantics, splits) when download completes.
2. Env-S harder response regime (observation noise) for the error-vs-depth curve (H3).
3. PHASE5_RESULTS.md after Gate E; studio deliverables only after all gates.

## Open questions

- Whether any MF-posterior regime can make stochastic planning matter (Env-C says no at
  alignment 0.6 — test with stronger iALS training, e.g., 2000+ users).
- H3 error-vs-depth interaction needs a regime where the response model is
  genuinely hard to learn.
