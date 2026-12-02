# H9 server execution protocol (2026-12-02)

Gate H9-A finds a partial existing implementation: Env-S already has a skip
identity transition in `EnvS.next_mode`, `step`, `DPPolicy`, `ModelDP` and
chance-node MCTS. MF planners instead use a weighted posterior update on skip;
Env-C uses negative assimilation. The H1-H4 report and `HybridPlanner` were read
from `origin/h4/cross-response-model`; they are not dependencies of this run.

This run is the **controlled Env-S mechanism ablation**, permitted by Gate H9-A.
It does not evaluate learned MF models or claim to complete every H9 extension.
No duplicate identity transition is introduced. Existing Phase 1/4/5 code stays
unchanged. The full H9 design remains in `H9_SELF_LOOP_TRANSITIONS_DESIGN.md`.

Frozen before running outcomes:

- Seeds 0-4, 2,000 paired simulated users per seed, initial mode/fatigue (0,0).
- Response logit offsets {-1.5, 0, +1.5}; time-drift probabilities {0, 0.15}.
- Time drift independently rotates the mode by one each exposure with the given
  probability, including after positive responses. This is a synthetic assumption.
- H=6, gamma=.9, 1,000 MCTS simulations per decision, existing UCT c=1.4 and
  greedy rollout. Search starts at actual episode time, fixing the old call-site
  behavior which started every decision at h=0. No free horizon extension.
- S0 is existing Env-S identity, S1 is an exact alias (no redundant search), S2
  adds correct time drift, S4 is exact true-environment DP. A separately named
  forced-positive-on-skip control changes only preference transitions, retaining
  true response probabilities, reward, fatigue and termination. It is not S0.
- All ten items are available in all arms; existing Env-S permits repeats.
  Every repeat consumes one step and incurs the same termination hazard.
  Additional exposure cost is zero, as in Env-S. Cooldown S3 is exploratory and
  deferred; no exposure-exclusion change is mixed into the primary comparison.
- MCTS policies are compiled at all 72 (time, mode, fatigue) states. Exact policy
  evaluation in the true environment gives J and oracle regret without MC noise.
  Paired simulated users additionally share response/termination/assimilation/
  drift uniforms per time step. Seeds are search replicates, not new catalogs.
- CIs: 2,000 paired hierarchical bootstrap draws (seeds, then users). Contrasts
  across regimes are exploratory, without multiplicity-adjusted significance.
- Probabilities are known; no learned-response calibration claim. No censored
  data are generated; the experimental transition rejects non-boolean outcomes.
- Four worker processes; NumPy/BLAS threads fixed to one. Each run has a new
  directory, source hashes, per-cell JSON/NPZ, status, final results and report.

Gate verdict is **already implemented in Env-S**, regardless of the sign of the
negative-control comparison. The subsequent learned-MF study is completed and
reported separately in [H9_MF_EXECUTION.md](H9_MF_EXECUTION.md).

Commands (from the isolated server project, with its configured Python):

```bash
python experiments/h9/audit_transition_semantics.py --output outputs/h9/<run>/transition_audit.json
python -m pytest -q tests/test_h9_no_response_transition.py tests/test_env_s.py tests/test_fold_in.py tests/test_ials.py tests/test_metrics.py tests/test_planning.py
python -u experiments/h9/run_self_loop_ablation.py --output outputs/h9/<run>/ablation --seeds 5 --sims 1000 --users 2000 --workers 4
```

`scripts/run_h9_server.sh RUN_ID` combines the audit and ablation, rejects existing
run IDs, and records the launcher PID and exit code. Launch it in tmux to survive
SSH disconnects. The server uses an isolated Python 3.11 environment.

Historical preflight limitation: `src/mf_mdp/data` was absent from the H9 git
snapshot. The old `test_mcts_leaf.py` cannot collect because it imports
`mf_mdp.data.movielens`; KuaiRand/data-dependent tests are affected too. Do not
describe that targeted preflight as a successful full-suite run. The later MF
work restored the source package and passed the full suite (see the MF report).

## Launch record

Main run `run_20261202T093755Z` started on adrianna on 2026-12-02 at 12:37:55
Europe/Moscow. Server project: `/root/work/mf-mdp-h9`; tmux session:
`h9_run_20261202T093755Z`. Preflight: 34 tests passed in 66.72 s; the 2-cell
smoke completed successfully. Python 3.11.18, NumPy 2.4.6, pytest 9.2.0.

Monitor from the Mac:

```bash
ssh root@176.53.248.106 'cat /root/work/mf-mdp-h9/outputs/h9/run_20261202T093755Z/ablation/status.json'
ssh root@176.53.248.106 'tail -20 /root/work/mf-mdp-h9/logs/run_20261202T093755Z.log'
```

Final report: `outputs/h9/run_20261202T093755Z/ablation/REPORT.md` under the
server project. `exit_code` in the run directory is written when the launcher
exits. Verify both status and exit code before interpreting final results.

## Completed results

All 30 cells completed in 279.6 s; launcher exit code 0. Results were downloaded
to the matching local `outputs/h9/run_20261202T093755Z/` directory. Verified all
seed/regime combinations, source hashes, finite J and nonnegative exact oracle
regret. No claim is made for learned MF models or the optional cooldown arm.

The audit conclusion stands: skip identity already exists in Env-S. S1 aliases
S0 by design after the audit, so their zero difference is not independent
experimental evidence for a new implementation. The useful contrast is against
the separately named forced-positive-on-skip control.

| Response logit offset | True drift | S1 minus forced-positive control, paired delta J [95% CI] | S2 minus S0, paired delta J [95% CI] |
|---|---|---|---|
| -1.5 | 0 | +0.10883 [0.08763, 0.12882] | 0 (same policy) |
| -1.5 | 0.15 | +0.06458 [0.02054, 0.10807] | +0.00080 [-0.00957, 0.01493] |
| 0 | 0 | +0.02568 [-0.00566, 0.06081] | 0 (same policy) |
| 0 | 0.15 | +0.01499 [-0.00109, 0.03189] | -0.02886 [-0.04408, -0.01477] |
| +1.5 | 0 | +0.00635 [-0.01300, 0.03241] | 0 (same policy) |
| +1.5 | 0.15 | +0.05365 [0.00878, 0.10001] | -0.01184 [-0.02669, 0.00251] |

With low response and no drift, J is 0.34612 for S1 versus 0.23729 for the
forced-positive control. The difference also holds under exact true-environment
policy evaluation: +0.10591. Thus treating a skip as positive assimilation hurts
this synthetic regime; this is not a gain over the existing S0 baseline.

Modeling the correct drift does not reliably help at the fixed MCTS budget, and
at the default response level it lowers J. Exact evaluation of those policies
confirms a delta of -0.02948. The experiment does not isolate why the finite-budget
search produces worse policies; it does not establish that drift information is
intrinsically harmful. All interval comparisons are exploratory, unadjusted for
multiple comparisons, on one catalog with five search seeds.
