# History-only ALS states versus exact iALS transitions

[Short Russian findings](findings_ru.md) · [Five-page PDF](comparison_ru.pdf) ·
[Complete tables](tables_ru.md)

Completed December27,2026:10validation and30test evaluations, all exits0.
Independently checked5,469,331 rankings;25 formula tests passed. Local seed/user
aggregation and paired bootstrap match the preserved server report to at most
1.25e-16. See [execution notes](execution_notes.json) and
[input/run provenance](provenance.json).

State effects depend on the dataset. Standard iALS improves dot over the archive
state in six conditions with positive exploratory paired nDCG intervals, but
hurts KuaiRec LLN. Strength helps Plan-1 modestly on MovieLens. No tested MCTS
variant establishes a gain over the validation-best static baseline. Calibrated
VK_UP LLN Plan-1 beats dot/popularity, while its ordinary cosine is stronger.
Numerical proximity to a published MovieLens cell does not reproduce its
relative planning gain.

The [registered protocol](PROTOCOL.md) separates a controlled formula comparison
from a bounded attempt to reproduce arXiv:2607.02115v2. This series reuses the
previously validated item factors for all five datasets, both LLN/GTS protocols,
and seeds 0/1/2. It does not retrain eight representation models.

The supplied archive already trains iALS, with confidence `1+alpha*count`.
Its user state, however, uses only positive history, with unit weight per event.
The article specifies a full-catalog iALS root and a unit-addition transition.
The new `ials_fold_in.pdf` specifies replacement of the item's old
confidence/preference pair. These are three distinct references:

| Reference | Root precision and RHS | First unseen positive |
|---|---|---|
| Archive A0 | `lambda I + sum_events vv'`, `sum_events v` | `delta=1, kappa=1` |
| Article-unit control | `lambda I + V'V + alpha sum_i n_i vv'`, `sum_seen (1+alpha*n_i)v` | `delta=1, kappa=1` |
| Exact standard iALS C3 | Same root as article-unit | `delta=alpha, kappa=1+alpha` |

With `z=P v` and `l=v'P v`, the exact update is
`P+=P-delta zz'/(1+delta*l)`,
`u+=u+z*(kappa-delta*u'v)/(1+delta*l)`.
The other confidence schemes and repetition/intensity controls are specified
in the protocol. Search does not repeat an item, so every hypothetical positive
is a first interaction; the initial state still accounts for historical repeats.

The common item representation isolates the effect of constructing and updating
the user state. It cannot establish which confidence-specific training objective
would produce the best independently retrained representation.

## Data and selection

The original splits, thresholds, train-popularity action catalogs and all-target
denominators remain unchanged. Prepared source arrays are never overwritten.
VK's event ordering uses official week indices and stable within-file row order,
not observed event timestamps; the within-week temporal order remains an
approximation inherited from the existing preparation.
`prepare_strengths.py` recovers the original event intensities, proves exact
event/order/offset parity in all ten conditions, and uses the train mean alone
for normalization. The test intensity is never used in state construction.
KuaiRec's clipped intensity is constant by construction; C4=C3 there.

Validation uses up to 1000 users with the previous MF-selection sampling seed;
test uses up to 2000, with seed20261219. Search uses a fixed nested group of up to
500 users, sampling seed20261227. The full and nested results are separate.
All methods, factor seeds and formula variants share the relevant users/targets.
Test periods were explored before: these results are exploratory.

Fold-in calibration uses multipliers 0.1/1/10/100 on the previously selected
lambda and eta0/0.1/1, separately for A0, article-unit and C3. Select by seed0
validation Plan-1 post-cosine nDCG, then freeze for all test seeds.
It changes user-state regularization only, without refitting item factors.
Every formula comparison in the primary tables keeps the original lambda.

## Search and reproducibility limits

Plan-1 scores a hypothetical first positive independently for each item.
Greedy and MCTS optimize the same post-transition cosine plus alignment reward.
The fixed common pool is the union of C3-root top50 dot, cosine and Plan-1
(at most150 items). Each variant also has static and Plan-1 controls in this pool.
Static methods keep all allowed items when compared as unrestricted baselines.

The exact action-coordinate kernel maintains `K=W P W'`, `B=W P² W'`,
`t=W P u`, `q=W u` and `u'u`, so cosine norms remain correct after every update.
MCTS uses 256 simulations, width5, c_uct0.1, gamma0.95 and horizon10.
Rewards are normalized as `(r+1)/(2+eta)` for UCT/backpropagation; reported
trajectory objectives are in the original reward units. The leaf estimate is
the best current normalized immediate reward times the remaining geometric sum.
Q-path readout is completed greedily if the searched prefix is shorter than10.
This series does not use a rollout for leaf evaluation.

This is a bounded reconstruction, not the authors' exact configuration.
The article's missing MF hyperparameters, splits and search settings remain
unknown. Our expansion is by immediate reward in a fixed pool, whereas the
article describes ANN expansion near the current user. The leaf definition is
our documented choice. The article's equation uses pre-transition relevance
while its Plan-1 description mentions post-fold-in evaluation; both are retained
for the article-unit control. The supplied archive is represented by its
unchanged state semantics with the common planner, rather than its old full
search implementation; previous untouched-archive runs remain in
[archive_comparison](../archive_comparison/README.md).

## Execution and evidence

Server workspace: `/root/work/mf-mdp-als-vs-ials`.
The pinned environment is shared with planning-gain; see
[requirements.lock](../planning_gain/requirements.lock).
H14 was found active again and its six processes were SIGSTOP-paused under the
owner's earlier stop instruction. The pause record is in the previous workspace:
`/root/work/mf-mdp-remaining-benchmarks/outputs/h14_paused_20261227T184030Z.json`.
Do not resume those processes.

```bash
export PYTHONPATH=src
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
.venv/bin/python -m pytest -q \
  experiments/als_vs_ials/test_formulas.py tests/test_study_ials.py
mkdir -p outputs
.venv/bin/python experiments/als_vs_ials/prepare_strengths.py
printf '%s\n' "$?" > outputs/prepare.exit
# Each in a persistent session, after successful preparation:
.venv/bin/python experiments/als_vs_ials/launch.py
.venv/bin/python experiments/als_vs_ials/audit.py --watch
.venv/bin/python experiments/als_vs_ials/finish.py
```

The launch script requires `outputs/prepare.exit` to contain0; the preparation
shell records this exit status. Six independent condition workers each run
validation before their three tests. `--resume` only reuses successful jobs with
matching manifests and registered runtime sources.

Independent checks compare dense catalog normal equations with initial states,
multi-step transitions, post-transition cosine, pre-transition reward and
discounted tree objectives. The auditor recomputes every saved Recall/nDCG and
aggregate, verifies manifests/source hashes, users and targets, candidate and
history restrictions, validation argmax, and C4=C3 / no-repeat A0=C0 identities.
The original C3 static metrics must exactly match prior MF-validation results.

Per-user metric arrays are retained in ignored `outputs/audit/`; raw rankings
remain in ignored `outputs/evaluation/`. `provenance.json` publishes only
source/input/factor/run identities and aggregate metadata. No raw interactions,
checkpoints or user predictions go into git. The public reference CSV is
extracted from the exact locally supplied article PDF/text, with source hashes.

Bootstrap intervals use10000 paired resamples after averaging the three seeds
per user. Both Recall and nDCG are retained. The CSV also records the number of
users contributing positive/negative differences; intervals are exploratory
and unadjusted for multiple comparisons.

Static latency0 is an unmeasured placeholder. Tree latency includes construction
of the action kernel and the search itself, excluding initial user-state solves.
Cached identical variants reuse their ranking and measured latency.

To reproduce the summary locally after transferring the compact audited
evidence (the main raw-ranking audit is performed on the server):

```bash
rsync -az root@176.53.248.106:/root/work/mf-mdp-als-vs-ials/outputs/audit/ \
  outputs/als_vs_ials/audit/
.venv/bin/python experiments/als_vs_ials/summarize.py \
  --input outputs/als_vs_ials/audit --output research/als_vs_ials
.venv/bin/python experiments/als_vs_ials/render.py --report research/als_vs_ials
.venv/bin/python experiments/als_vs_ials/overview.py --report research/als_vs_ials
.venv/bin/python experiments/als_vs_ials/plot.py --report research/als_vs_ials
```
