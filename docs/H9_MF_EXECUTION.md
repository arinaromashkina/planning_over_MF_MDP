# H9 learned-MF execution protocol (2026-12-02)

The requested extension uses trained iALS factors and learned response/hazard
models, evaluated by closed-loop returns in the true continuous Env-C simulator.
This is MF planning, with controlled synthetic feedback; it is not real-log OPE.
Existing Phase 1/4/5 implementations stay unchanged.

## Audit findings and necessary controls

The Phase-5/H2 skip transition uses `alpha_w=-0.5*alpha, beta_w=0`. For SPD
precision A, the rank-one downdate is valid only when `1-0.5*alpha*v'Pv > 0`.
A seed-0 diagnostic with the previous 400-user Env-C setup found invalid proposals
on 99.87% of available item/state pairs with historical all-exposure MF training,
and 98.67% with positive-only training (min denominator -1.935 and -2.111).
The raw legacy transition is thus excluded from valid primary comparisons.
Every run records this audit again on its own training and validation states.

`S0_repaired_negative` adds `+0.5*alpha*v*v'` to precision with no positive
right-hand-side contribution: a valid negative observation. This is explicitly
a corrected baseline, not a numerically identical reproduction of historical S0.
The positive branch always uses `(alpha, 1+alpha)`.

Historical training and actual-history fold-in treated all exposures as positives.
This run trains MF on engagement events only and shares one positive-only real
observer across all arms. Every confirmed exposure, including skip, enters the
exclusion set. The only experimental change within a contrast is the *imagined*
skip transition. Belief identity is not a claim that skips contain no information
about a user's preferences. Censored/unobserved data are not simulated and cannot
be passed as negative outcomes.

The previous missing Python data package was recovered verbatim from
`adrianna:/root/work/mf-mdp/src/mf_mdp/data/{__init__,movielens,kuairand}.py`.
The root-data ignore/sync rules are anchored so this source package is retained;
actual datasets remain excluded. No dataset download is required for this run.

## Frozen protocol

- 5 seeds; 3 true regimes x 2 response offsets = 30 independently trained cells.
  Per cell: 2,000 training users, 400 disjoint validation users, 200 evaluation
  users. Training, validation, evaluation and search use distinct RNG streams.
- Env-C: 30 items, d=16, H=6, gamma=.9, alpha_pos=.35, noise=.5 and the existing
  reward/fatigue/termination equations. Initial theta is unit-normalized, so the
  first-step dot product has the stated cosine meaning. No repeat exposures.
- True regimes: `legacy_negative` retains the existing alpha_neg=-.2 and lam=.1
  toward zero; `skip_identity` uses alpha_neg=lam=0; `skip_drift` uses alpha_neg=0,
  lam=.1 and an independently seeded unit anchor (time drift, including positive
  steps). The old zero anchor would produce no directional drift on skip.
- Response logit offsets {-1.5, 0}; all arms in a cell share the same true world.
- iALS: dim16, alpha10, lam.1, 15 iterations. Existing logistic heads: l2=.001,
  lr=.5, 800 steps; existing ten decision features, normalization fitted on train.
  Validation metrics are diagnostic only; there is no selection on test returns.
- Arms: repaired negative update; `S1_identity` preserves P,u; `S2_skip_decay`
  preserves P and multiplies u by .9 after skip; positive-on-skip control folds in
  both outcomes as positive. S2 is an explicitly chosen MF-space time-decay
  heuristic; it is not an identified map of true theta drift into MF space.
- Candidate set is the complete unexposed catalog, shared across arms. No
  top-L differences can introduce candidate-pool confounding at a fixed state.
- Search methods: exhaustive expected depth-2 Bellman lookahead (the existing
  MF baseline's depth, with all candidates) and chance-node UCT, 200 simulations,
  c=1.4, depth2 with the same exact one-step expected-reward leaf. Depth is capped
  by actual remaining horizon; decisions at the last step are greedy. The UCT
  action readout is highest sampled Q. Every skip leaf is at the next depth.
- Quality controls: `logged` uses the existing engagement-shrunk item-quality
  proxy (shrink=5); `true` supplies only true item q as a privileged reward
  control. Both use the same historical `q*max(cos(u,v),0)*(1-.3*f)` proxy and
  learned response probabilities within each contrast. True q does not remove
  MF-state error or the positive-cosine approximation; no claim that it does.
- Common greedy-MF references and a privileged true-model depth-2 reference.
  The latter integrates logit noise using 16-node Gauss-Hermite quadrature.
  It is not a full-horizon optimum: report a reference gap, not exact regret.
- Paired users share initial theta and per-step response/noise/termination draws.
  Search randomness is independent of those draws and matched across MF arms.
  All actions consume a step, update exposure state and face the same hazard.
- Primary: identity minus repaired negative true J, separately by regime,
  quality control and search method. Secondary: positive-control and decay
  contrasts; response calibration, no-response rate, exposure count, latency,
  leaf count, reference gap. 2,000 hierarchical paired bootstrap draws resample
  seeds then users. Comparisons are exploratory without multiplicity adjustment.
- The optional cooldown/re-exposure arm is not included; it changes action
  availability and requires a separate protocol. No real-data claim is made.
- Four worker processes, one BLAS thread each. Per-policy returns, model weights,
  validation/audit, source hashes and status are checkpointed per cell.

## Launch and monitoring

Use the isolated Python 3.11 server project `/root/work/mf-mdp-h9`:

```bash
PYTHONPATH=src .venv/bin/python -m pytest -q
bash scripts/run_h9_mf_server.sh <unique_run_id>
```

The launcher is run inside tmux; `outputs/h9_mf/<run>/exit_code` is written on
exit. Read `ablation/status.json`, per-cell `status.json`, `planning_results.json`
and `REPORT.md`. A successful launch does not imply a positive H9 verdict.

## Launch record

Run `run_20261202T102212Z` started on adrianna at 2026-12-02 13:22:12
Europe/Moscow. Tmux session: `h9_mf_run_20261202T102212Z`. The full suite passed:
77 tests in 69.51 s. The smoke covered all three true regimes and all 19 policies
per cell (8 evaluation users); its artifacts were validated and exit code was 0.

```bash
ssh root@176.53.248.106 'cat /root/work/mf-mdp-h9/outputs/h9_mf/run_20261202T102212Z/ablation/status.json'
ssh root@176.53.248.106 'tail -20 /root/work/mf-mdp-h9/logs/h9_mf_run_20261202T102212Z.log'
```

Each cell also writes its own `status.json` with the active policy and completed
policy count. The immutable launch-time protocol copy is
`outputs/h9_mf/run_20261202T102212Z/PROTOCOL.md` on the server. Outputs and logs
are git-ignored; no commit or push was performed.

## Completed results

All 30 cells completed in 1,123.1 s (18 min 43 s), launcher exit code 0. The
results were downloaded locally under the same `outputs/h9_mf/<run>/` path.
Checked all 570 per-policy return arrays (200 users each), recomputed the 72
reported contrast means, and verified source/protocol hashes and cell coverage.

The main result is **no demonstrated advantage of identity over valid negative
evidence at this scale**. All 24 identity-minus-repaired-negative confidence
intervals include zero across true regimes, response levels, search methods and
quality controls. Point estimates range from -0.00330 to +0.00261 in true J.
This is not a formal equivalence result and does not establish zero effect at
other depths or scales.

Identity beats the separately named positive-on-skip control in 18 of 24
comparisons using the original, unadjusted 95% intervals; the other six include
zero. The MF-space decay heuristic has no interval excluding zero versus
identity (0/24). Thus the experiment supports distinguishing skips from positive
responses against that misspecified control, without establishing extra benefit
from an identity transition over the corrected negative-observation baseline.

Illustrative cell: true `skip_identity`, response offset 0, logged item quality:

| Search | Repaired negative J | Identity J | Identity minus repaired negative, paired delta J [95% CI] |
|---|---|---|---|
| Exact depth2 | 0.16564 | 0.16824 | +0.00261 [-0.00013, +0.00775] |
| MCTS depth2, 200 sims | 0.14276 | 0.14163 | -0.00113 [-0.00338, +0.00117] |

In that cell, exact depth2 identity minus positive-on-skip is +0.02337
[+0.00317, +0.04278]. Its privileged true-model depth2 reference reaches J=0.68050;
the substantial reference gap is observed, but this experiment does not isolate
which representation/model component causes it.

The raw historical precision error also reproduced: 92.24%-99.90% of inspected
training-state candidate proposals have nonpositive downdate denominators across
the 30 cells. The primary baseline is explicitly repaired; these results must
not be described as a valid comparison with the unrepaired historical code.
All scientific conclusions remain limited to synthetic MF planning at depth2.
