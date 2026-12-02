# H10 execution record (2026-12-02)

Protocol: [H10_BUDGET_ADAPTIVE_MCTS.md](H10_BUDGET_ADAPTIVE_MCTS.md).
Implementation: `src/mf_mdp/planning/budget_mcts.py`; runner:
`experiments/h10/run_budget_scheduler.py`.

## Launch

- Run: `run_20261202T104657Z`, started 2026-12-02 13:46:57 Europe/Moscow.
- Server: `adrianna` (`root@176.53.248.106`). Isolated source directory:
  `/root/work/mf-mdp-h10`; separate copy of the validated Python 3.11 environment.
- Tmux session: `h10_run_20261202T104657Z`. Two CPU workers, one BLAS thread
  each. H9's source directory and jobs were not modified.
- Command: `bash scripts/run_h10_server.sh run_20261202T104657Z` (all defaults).
- 5 training seeds, 64 training / 3 validation / 8 test catalogs; two trained
  schedulers per seed, each 240 batches x 4 real-environment episodes.
- Train budgets 8/16/32/64; evaluate 8/16/24/32/48/64. Five equal-budget search
  methods plus greedy, high-budget UCT (512) and exact DP references.
- B is a simulator-transition-call budget including revisits. Newly allocated
  nodes and scheduler overhead are recorded separately.
- Source archive: `outputs/h10/source_20261202T1040.tar.gz` locally;
  server archive with the same basename. Explicit source/config/test/doc paths
  only; no datasets, credentials, previous results or local environment.
- Base Git revision: `ec35fb158547234f9e1e80778d9a6988045ac54f`, plus existing
  uncommitted H9 changes and the new H10 files. No commit/push was performed.
  The actual Python source SHA256 manifest is in `experiment/config.json`.
  A launch-time protocol copy is stored as `PROTOCOL.md` next to `experiment/`.

## Verification

- Local full suite: **107 passed** (including 30 new H10 checks).
- Server full suite: **107 passed in 71.53 seconds**.
- Local end-to-end smoke: completed; 6 budgets x 8 policies, valid exact regret
  and exact transition-call accounting. This is a pipeline check, not evidence
  for the hypothesis.
- Server smoke: `smoke_20261202T1040`, 10.3 seconds, launcher exit code **0**.
  All budget/policy combinations, selected and final checkpoints, source hashes
  and final status were checked. Its verdict is explicitly non-inferential.
- Main run completed: **5/5 seeds, 472.53 seconds, launcher exit code 0**.
  Downloaded all artifacts and independently re-evaluated **1,920 policy tables**.
  Verified 23 launch-source files, every budget counter, all return means, model
  checkpoints and exact reproduction of aggregate bootstrap results.
  Audit: `outputs/h10/run_20261202T104657Z/verification.json`.

## Monitoring and artifacts

```bash
ssh root@176.53.248.106 'cat /root/work/mf-mdp-h10/outputs/h10/run_20261202T104657Z/experiment/status.json'
ssh root@176.53.248.106 'tail -20 /root/work/mf-mdp-h10/logs/run_20261202T104657Z.log'
ssh root@176.53.248.106 'cat /root/work/mf-mdp-h10/outputs/h10/run_20261202T104657Z/experiment/seed_0/status.json'
```

Run directory: `/root/work/mf-mdp-h10/outputs/h10/run_20261202T104657Z/`.
The launcher writes `exit_code` at exit. `experiment/results.json` and
`experiment/REPORT.md` appear after all five seeds finish. Each `seed_N/` saves
leaf weights, both schedulers' selected/final weights and validation history,
partial/final metrics, paired user returns and full policy tables.

Completion requires `status=completed`, 5/5 seeds and launcher exit code 0.
Do not treat validation improvements or successful launch as a positive H10
result. The controlled known-model Env-S scope does not establish an MF or
real-user gain. Equal transition counts do not establish equal runtime.

The artifact verifier is `experiments/h10/verify_run.py RUN_ROOT`. It re-evaluates
every saved policy, verifies paired-return means, all budget counters and model
shapes, checks launch-source hashes, and reproduces the aggregate bootstrap.
It was checked against the server smoke (48 policy tables, 23 source files).
The verifier was added after the launch and is not part of its source manifest.

## Completed results

**H10 is inconclusive in this controlled environment.** The primary learned-minus-
UCT difference is +0.006793, crossed-bootstrap CI95 [-0.022069, +0.035826].
This does not establish a reliable gain. All six per-budget CIs include zero.
No hyperparameters or checkpoints were changed after inspecting test outcomes.

| Transition budget B | Learned J | UCT J | Difference J | 95% CI |
|---|---|---|---|---|
| 8 | 0.732317 | 0.694896 | +0.037421 | [-0.012949, +0.085353] |
| 16 | 0.764877 | 0.755850 | +0.009027 | [-0.031786, +0.054568] |
| 24 (unseen) | 0.762921 | 0.757411 | +0.005510 | [-0.035305, +0.043837] |
| 32 | 0.775276 | 0.785369 | -0.010093 | [-0.043293, +0.020447] |
| 48 (unseen) | 0.796519 | 0.803567 | -0.007048 | [-0.034170, +0.022091] |
| 64 | 0.814769 | 0.823951 | -0.009182 | [-0.029773, +0.012556] |

Budget conditioning is also unproven: learned minus budget-blind is +0.008364,
CI95 [-0.004179, +0.022768]. Learned minus the untrained architecture is +0.007173,
CI95 [-0.007644, +0.022897]. One of the five seeds selected the initial untrained
checkpoint for both variants; the other four selected trained checkpoints.
These ablations are exploratory.

References, averaged over held-out catalogs: greedy J=0.790382, 512-call UCT
J=0.924086, exact DP J=0.981084. Thus low-budget search often loses even to the
myopic reference. This first experiment is not a successful acceleration result.

The allocation mechanism changes: at B=64 the mean deepest sampled path per
queried state is 2.342 steps for learned versus 1.833 for UCT. At B=8 UCT's
randomized first-visit rule cannot reach a second step with ten root candidates,
whereas learned reaches mean maximum depth 1.594. This architectural difference
is one reason the untrained-scheduler control matters. These observations do not
isolate why a deeper tree fails to improve return reliably.

Mean search latency across the same 72 queried time/state pairs and all seeds/
worlds is 1.020 vs 0.558 ms at B=8, and 8.048 vs 3.613 ms at B=64 (learned vs UCT).
Scheduler overhead costs about 1.8-2.2x on this cheap finite-state simulator;
shared value-table setup is recorded separately. No equal-wall-clock comparison
or speedup claim is justified by equal transition budgets.

The evidence supports retaining this as a tested research implementation with
an inconclusive first result. Further work should distinguish action-prior learning
from depth-cutoff allocation and check leaf-value error before transferring claims
to MF states or expensive learned world models. This run does not identify a
cause or refute all budget-aware schedulers.

Local full artifacts: `outputs/h10/run_20261202T104657Z/`.
The final report and machine-readable aggregate are in `experiment/REPORT.md`
and `experiment/results.json`; the same run remains on the server.
