# Frozen-rule replication and reward-matched search

The completed [YAMBDA and official VK continuation](../remaining_benchmarks/README.md)
extends this comparison to the other three datasets under both LLN and GTS.

[Findings in Russian](findings_ru.md) · [Complete comparison tables](tables_ru.md) ·
[Paired-effect figure](paired_effects.pdf)

This continues [planning_gain](../planning_gain/README.md). The previous positive
result was matched-confidence post-transition dot Plan-1 on200 KuaiRec GTS users.
The previous trees used pre-transition rewards. This series tests that rule on
all eligible users, on two fixed rolling windows, and with reward-matched search.
See the [registered protocol](PROTOCOL.md) for all grids and decision rules.

## Run layout

Server: `/root/work/mf-mdp-planning-followup`, sharing the pinned venv of
`/root/work/mf-mdp-planning-gain`. Same Python3.11/CUDA13/implicit0.7.3 backend;
see [package lock](../planning_gain/requirements.lock). Source and outputs are
separate. Prior datasets/factors are read without modification. Keep H14 stopped.

```bash
export PYTHONPATH=src
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
.venv/bin/python -m pytest -q experiments/planning_followup/test_kernel.py
# Run each in its own persistent terminal from the project root.
.venv/bin/python experiments/planning_followup/launch.py expanded
.venv/bin/python experiments/planning_followup/launch.py rolling
.venv/bin/python experiments/planning_followup/launch.py search
# After every queue has exit_code=0:
.venv/bin/python experiments/planning_followup/pool_controls.py
.venv/bin/python experiments/planning_followup/audit.py
.venv/bin/python experiments/planning_followup/summarize.py --input outputs --output research/planning_followup
.venv/bin/python experiments/planning_followup/render.py --report research/planning_followup
```

Launchers refuse existing output directories. Expected queue exit records:
expanded16 (4conditions x validation +3tests), rolling41 (preparation +4conditions
x4profile fits +2extra seed fits +validation +3tests), search8 (2conditions x
validation +3tests). Total24new MF fits,10validation comparisons and30tests.

The expanded comparison reuses previous selected factors. Rolling windows
reselect MF/checkpoint using their own all-user validation dot nDCG. All factor
seeds share the exact same test users. Baseline selection refers to ordinary
popularity/dot/cosine; leverage-only and item-norm are predeclared diagnostic
static controls and remain visible regardless of who wins. They must not be
silently dropped from claims about the value of planning.

The fixed Plan-1 score is `(q+(1+alpha)*l)/(1+alpha*l)`, where `q=u'v` and
`l=v'Pv`. Unit-addition Plan-1 is `(q+l)/(1+l)`. Thus the confidence-consistent
rule changes the size of the self-shift. It is not a learned response model.

## Exact kernel search and its scope

Each user's fixed search pool is the union of root top50 dot and top50 matched
Plan-1. It contains their unrestricted top10 rankings. The100-item cap permits
exact rank-one updates to `K=V_pool P V_pool^T` and `q=V_pool u` using the same
confidence replacement. This is equivalent to latent-space updates within that
pool, not a catalog approximation of its scores. It cannot reach items outside
the fixed pool. Cosine/popularity/norm controls still rank the original catalog.

Candidates are ordered by current POST-transition dot reward. Beam explores all
10 positions. MCTS uses standard UCT (no cosine prior), full greedy rollout and
Q-path readout. Grid widths3/10, simulations256/1024; beam widths8/32. All use
gamma.95, eta0. Selected-method aliases reuse actual computed rankings. Report
searched prefix length separately from greedy completion;10-step returns do not
imply10expanded tree levels. Latency excludes initial state/kernel construction.

Tests compare each sequential kernel update and reward against independent dense
ALS equations, and beam against exhaustive permutation search. A three-validation-
user smoke checked runtime before the full search launch; only latency/status,
not its retrieval scores, informed the launch decision.

## Verification

```bash
rsync -az --include='*/' --include='*.json' --include='*.jsonl' --include='exit_code' --exclude='*' \
 root@176.53.248.106:/root/work/mf-mdp-planning-followup/outputs/ outputs/planning_followup/server/
.venv/bin/python experiments/planning_followup/summarize.py \
 --input outputs/planning_followup/server --output research/planning_followup
```

The server audit checks complete prepared-data manifests, actual timestamp ranges,
source/config identities, factor hashes, cold-factor zeros and recorded numerical
solver checks. The independent summarizer verifies all ranking metrics, cohorts,
validation selections and baseline parity between expanded and search tracks.
Missing checkpoint files are allowed only locally (`.npy`); the server checks them.

Bootstrap resamples users after averaging their three factor seeds;10000 draws,
no multiple-comparison correction. New rolling splits reuse previously studied
public data and are exploratory temporal stress tests, not a pristine holdout.
Fixed-window conditions with few eligible warm users remain in the report and
must not be replaced based on their outcomes. Primary contrasts are registered;
contrasts with norm/leverage controls are diagnostic. Raw inputs, checkpoints
and per-user predictions remain outside Git; only aggregates and hashes are tracked.

An explicitly post-hoc addendum evaluates norm/popularity/cosine within the exact
saved search pools, after the expanded norm control proved strong. These six
evaluations do not alter any selected configuration or ranking. Their role is to
separate catalog restriction from search quality. `finish.py` waits for all three
queues and runs pool controls, audit, summarization and rendering automatically.
