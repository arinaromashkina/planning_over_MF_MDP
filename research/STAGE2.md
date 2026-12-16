# Expanded validation, registered December 16, 2026

The owner instructed us to stop H14 and continue the new experiments. H14 was
stopped at 05:50:43 UTC; all 14 selected Python processes exited after SIGTERM,
with no forced kills. The two H14 tmux sessions were closed. Historical outputs
were retained. Evidence: `outputs/study/operations/stop_h14_20261216.json` on the server.

## Fixed next batch

Configuration: `configs/study/stage2.json`. All experiments use V only; T remains
unopened. Each run has a new output directory. The launcher freezes a copy of
the source tree and records hashes before starting children.

- Six KuaiRec world-model runs: LLN/GTS, seeds 17/41/97, up to 256 world users
  and 128 disjoint judge users, up to 512 events per user per window, 20 epochs.
- Six offline LIST runs: ML-1M/KuaiRec GTS, seeds 17/41/97, 200 collections
  (ten times the first pilot), up to 2,048 L/policy training roots and 1,000 V
  roots. Same SFT initialization for GRPO/REINFORCE; SFT-extra and exact-cohort
  Static-dot/Static-cos controls. Save policy checkpoints every 25 collections.
- Six dependent KuaiRec planning runs: LLN/GTS, seeds 17/41/97, 256 roots,
  using the corresponding verified X1 response model. These are LIST
  comparisons, not independent-judge SIM claims.

The C3 item factors are fixed at seed 17 for each dataset/protocol. Seeds in
this batch vary learned-model initialization and stochastic sampling, not
factor training. This differs from the original three-factor-seed confidence
experiment and must be kept separate when interpreting intervals.

## Corrections to the first world-model pilot

- Capture the latest L events, replaying the complete preceding history.
  Capture V from its beginning. Include complete timestamp groups at both caps.
- Split the captured L rows chronologically within user into 70% fit, 15%
  early stopping, 15% calibration; ties move together to the later partition.
  Feature normalizers use only that model's fit partition. Judges use their
  own disjoint L/judge users and their own normalizers.
- Fit a positive logit slope and an intercept on calibration only. Report
  both raw and calibrated predictions. This can correct prevalence offsets
  that temperature scaling alone cannot; it does not guarantee transfer.
- J0 is a logistic model of X0 plus F popularity, prefix event count and
  factor-vector norms. J1 is a separate small MLP on the same permitted features.
  J0 remains the primary judge; do not choose between J0/J1 based on V ECE.
- Add Q0, Qdot, A-wide and B-shuffle. Match Set20 to GRU within 1% in parameter
  count at d=64 (set hidden width 193); same events, output head and context
  dimension. A-wide uses width 256. B-shuffle permutes only past window events.
- Predict all tied events before incorporating any outcome from their group.
  H07 windows require strictly ordered distinct new items, as in the pilot;
  the expanded sample does not remove that population restriction.

The full research matrix remains incomplete. This batch does not claim H07
noninferiority, GRPO-SIM transfer, true-session reconstruction, float32 kernel
accuracy, or full-request latency. J0 calibration is checked after each run;
failure remains an explicit limitation, not permission to tune on T.

## Execution and acceptance

One child run at a time; one BLAS/OpenMP thread. Queue status updates every
10 seconds, with explicit child exit and verifier status. Failures are retained;
dependent jobs are blocked and unrelated jobs continue. Resume verifies
completed artifacts and never overwrites partial runs. Model/epoch and root
progress are recorded inside each run. Checkpoint files are saved for diagnosis;
automatic restoration of a partial policy optimizer is not implemented.

Before the full batch: numerical and causal tests, a short world-model smoke
run, a short policy smoke run, and independent artifact verification. Final
comparisons use user-macro metrics and paired user bootstrap after averaging
seeds within user. Validation intervals are descriptive.

## Completed batch and monitoring

All 18 jobs completed and passed verification at 10:41:27 Moscow on December 16,
2026, after 99.5 minutes. Queue exit code: 0. No jobs remained active at the
12:27 Moscow inspection. [Final validation report](report/stage2/findings.md)
and [interpretation](report/stage2/interpretation.md) are available locally.

Batch: `/root/work/mf-mdp-study-v1/outputs/study/stage2_20261216`.
Queue log: `outputs/study/stage2_20261216.launch.log`.
The batch's `status.json` contains the current child, heartbeat, verified count
and every failure. Each child has its own `status.json`, stdout log, exit record
and independent verification report. Aggregates refresh after each verified run
under the batch's `report/` directory.

From the local project:

```bash
bash scripts/check_study_stage2.sh
```

Preflight passed: 31 server tests; the world-model smoke run independently
verified 16,245 prediction rows, the policy smoke verified 224 metric rows,
and the planner smoke verified 42 metric rows. Smoke outputs are not included
in the 18-run research batch. Local core checks passed 25 tests; the calibration
optimizer test runs on the server because local SciPy is absent.
