# Reward-matched search on YAMBDA and the official VK benchmarks

[Findings in Russian](findings_ru.md) · [Complete comparison tables](tables_ru.md) ·
[Paired-effect figure](paired_effects.pdf)

Completed December 18, 2026: 30 new fits, 6 planner validations and 18 tests; all
queues exit0. Independent server and local verification recomputed 1,074,000
ranking rows. No selected tree establishes a gain over its validation-selected
static baseline. VK_IP GTS has a small exploratory Beam nDCG gain over greedy
(five contributing users), without an established gain over dot. All negative
conditions are retained.

This continues [the ML-1M/KuaiRec followup](../planning_followup/README.md) on the
three remaining datasets, under both LLN and GTS. Read the
[registered protocol](PROTOCOL.md) for all grids, cohorts and selection rules.
The evaluation is exploratory; these public test periods have been studied before.

## What is compared

Only iALS learns from train interactions. Dot, cosine, popularity, item norm and
leverage are static ranking rules. Plan-1 scores each hypothetical first positive
independently. Greedy updates the hypothetical history after each chosen item.
Beam and MCTS search multiple continuations. Every method shares the same factors,
user histories and targets within a condition and seed.

Training covers the complete prepared catalog; available actions are the fixed
train-popularity top5000, excluding history. Search restricts actions further to
the union of root top50 dot and top50 matched Plan-1 (at most100). This exact fixed
pool also gets norm/popularity/cosine controls, registered before evaluation.
All distinct heldout targets remain in metric denominators, including seen and
unreachable items. Coverage is reported rather than silently filtering them out.

The matched first-positive transition replaces baseline confidence1, preference0
with confidence1+alpha, preference1: deltaA=alpha*vv', deltab=(1+alpha)*v.
Matched Plan-1 score is `(q+(1+alpha)*l)/(1+alpha*l)`, where `q=u'v` and `l=v'Pv`.
The separate unit-addition control is `(q+l)/(1+l)`. Search optimizes discounted
post-transition dot, gamma.95, eta0. It uses standard UCT, not the article's
cosine-prior UCT. These explicit changes distinguish this empirical continuation
from an exact reproduction of the article's main planner configuration.

The kernel is unchanged from the prior followup. Its action-coordinate updates
are exact within the fixed pool. MCTS evaluates complete ten-step returns using
greedy rollout; its readout may contain a shorter searched prefix and a greedy
tail. Report both. Greedy with different positive expansion widths has the same
top-one choice and is checked for exact equality. Selected-tree rows alias the
chosen Beam/MCTS output, not a separately trained model.

## Execution

Server workspace: `/root/work/mf-mdp-remaining-benchmarks`. It shares the pinned
GPU environment from `/root/work/mf-mdp-planning-gain`; see the
[package lock](../planning_gain/requirements.lock). H14 remains stopped.
No datasets, model checkpoints or per-user predictions are committed.

```bash
export PYTHONPATH=src
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
.venv/bin/python -m pytest -q experiments/remaining_benchmarks/test_adapter.py
.venv/bin/python -m pytest -q experiments/planning_followup/test_kernel.py
# Separate persistent terminals; evaluation waits for each selected MF.
.venv/bin/python experiments/remaining_benchmarks/launch_training.py
.venv/bin/python experiments/remaining_benchmarks/launch_evaluation.py
.venv/bin/python experiments/remaining_benchmarks/finish.py
```

Six conditions × three new profiles ×80epochs, plus two extra seed fits at the
selected checkpoint:30new completed fits expected. Profile0's previously
verified learning curves are reused in addition. Choose MF by validation dot
nDCG on1000users, then search and the best of eight static baselines on those
same validation users. All18test jobs use2000shared users per condition and
three factor seeds. Validation6jobs plus test18jobs gives24evaluation exits.

The initial YAMBDA LLN profile5 numerical failure is preserved in
`outputs/failed_attempts`; a single same-configuration retry is documented in
the protocol. The diagnostic probes do not enter selection. `--resume` preserves
completed fits, verifies their manifests and archives the failed fit before its
retry. Wait for the old training exit marker to be archived before restarting
dependent queues; otherwise they correctly stop on the stale failure marker.
The December18 resume adds one automatic unchanged retry for a numerical
residual failure, verifies/skips successful jobs, and permits six independent
evaluation workers on the eight-core server. Ranking, fitting and selection
implementations are unchanged. Historical launcher/report-helper hashes are
retained in configs; the verifier distinguishes these auxiliary revisions from
the unchanged numerical runtime sources (all of which must match exactly).

## Verification

The adapter test compares unit and matched Plan-1 scores with independent dense
normal-equation solves, including repeated history and a history item outside
the action catalog. Kernel tests compare sequential updates/rewards with dense
solves and beam with exhaustive permutations.

After both queues have exit_code0, `finish.py` runs:

```bash
.venv/bin/python experiments/remaining_benchmarks/audit.py
.venv/bin/python experiments/remaining_benchmarks/summarize.py \
  --input outputs --output research/remaining_benchmarks
.venv/bin/python experiments/remaining_benchmarks/render.py \
  --report research/remaining_benchmarks
```

The server audit checks all prepared input hashes,36factor files (including six
reused ones), numerical residual/loss checks and factor identities in every
evaluation config. Cold means zero training interactions in the FULL catalog,
not exclusion from the top5000 action pool. The audit copies JSON evidence for
reused fits into `outputs/reused` without copying their large factors.

The independent summarizer recomputes1,074,000ranking rows:432,000from MF
validation curves,102,000from planner validation and540,000from tests. It checks
validation choices, same users/targets across methods and seeds, factor-training
versus planner-validation metrics, unique recommendations, pool membership,
selected-tree aliases, and all stored aggregates. Missing `.npy` files are
allowed only in transferred evidence; the server audit checks the originals.

For intervals, average the three factor seeds for each user before10,000paired
user bootstrap resamples. Both Recall and nDCG are reported; no multiplicity
correction or claim of a pristine confirmatory holdout. Search latency measures
only the search itself, excluding state/kernel construction. Static latency
values0 are placeholders and must not be interpreted as measured zero cost.

```bash
rsync -az --include='*/' --include='*.json' --include='*.jsonl' \
  --include='exit_code' --exclude='*' \
  root@176.53.248.106:/root/work/mf-mdp-remaining-benchmarks/outputs/ \
  outputs/remaining_benchmarks/server/
.venv/bin/python experiments/remaining_benchmarks/summarize.py \
  --input outputs/remaining_benchmarks/server --output research/remaining_benchmarks
```

Preserve the server's verification report before local recomputation. Aggregated
CSV, source/input hashes, figures and readable Russian tables are the shareable
artifacts; raw per-user outputs stay in the ignored evidence directory.

`source_snapshot.json` records sources at the server audit time. Later changes
to report/resume helpers are distinguished from the unchanged numerical runtime
in `verification.json`; historical non-runtime planning_gain audit/summarize/
reference helpers are treated in the same way. `execution_notes.json` confirms
that the two failed numerical attempts and successful retries had byte-identical
configs. The failures remain preserved; their root cause is not established.

The post-hoc descriptive check below counts users contributing to each primary
contrast, without changing any selection or ranking. On VK_IP GTS, only five
users change seed-averaged nDCG between Beam and greedy (four up, one down).

```bash
.venv/bin/python experiments/remaining_benchmarks/effect_support.py \
  --input outputs/remaining_benchmarks/server --report research/remaining_benchmarks
```
