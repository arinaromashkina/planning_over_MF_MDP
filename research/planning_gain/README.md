# Stronger MF and useful planning

[Findings in Russian](findings_ru.md) · [Full comparison tables](tables_ru.md) ·
[Learning curves](learning_curves.pdf)

Follow-up: [full-cohort replication, temporal windows and deeper search](../planning_followup/findings_ru.md).
The positive Plan-1 versus dot effect persists on full KuaiRec GTS, but a
predeclared item-norm static control is stronger. Reward-matched MCTS improves
nDCG over greedy while still losing to the norm control within the same pool.

The owner explicitly changes the objective: investigate poor static-dot quality
and seek an honest planning gain without waiting for unavailable author settings.
The [registered protocol](PROTOCOL.md) separates convergence, representation
selection and planning. This is an empirical extension, not recovered author code.

## What is trained

Only the iALS user/item factors. Training uses counted confidence
`c_ui = 1 + alpha * interaction_count` for positive pairs and confidence one for
unobserved pairs. No GRPO, response model or value network is trained here.
Planning keeps item factors fixed and updates the user profile under an imagined
positive response. All baselines share factors, histories, action pools and targets.

The original profile is d48/alpha40/reg0.1/10 iterations. Learning curves extend
it to80 iterations on all five datasets and both protocols. A larger finite
profile grid is evaluated only on ML-1M and KuaiRec. Profile and checkpoint are
selected by validation dot nDCG on up to1000 users, seed0. Planner tuning uses100
validation users; tests use200 fixed users and three factor seeds. The100-user
planner cohort is a separate deterministic sample from the same validation split,
not a nested prefix of the1000-user MF sample. Test periods were inspected before
this study; intervals are exploratory and do not account for all prior searches.

## Compute and dependencies

Executed in `/root/work/mf-mdp-planning-gain`, Python3.11.18, NVIDIA L4 with
CUDA13 driver. [requirements.lock](requirements.lock) pins the executed environment.
`implicit==0.7.3` uses64 CG iterations and float32 GPU factors. `rmm-cu13==26.2.0`
provides the compatible ABI;26.10 did not. The backend preloads the pip CUDA
libraries before importing implicit. Validation profiles are solved exactly in
float64. The library receives complete confidence values, so its alpha is one.
Initialization matches the archive's NumPy normal initialization.

A real ML-1M preflight compares the GPU fit with the saved original NumPy fit.
Independent tests check dense ALS equations, weighted loss, both transitions,
rewards, exhaustive beam search and full-horizon MCTS rollout returns. Each
production fit checks the last-updated-item normal-equation residual and an
independently computed objective. These checks do not prove global optimality
or that training loss predicts recommendation quality.

Prepared datasets are reused unchanged from the prior official-data study:

- ML-1M/YAMBDA: `/root/work/mf-mdp-archive-v-paper/data/common_v1`.
- KuaiRec/VK: `/root/work/mf-mdp-official-data/data/prepared`.
- KuaiRec: primary small matrix, watch_ratio>2, excluding missing timestamps.
- VK_IP/VK_UP: complete official slices; YAMBDA: full50M-listens release.
- VK and YAMBDA retain all factors but restrict recommendation actions to the
  train-popularity top5000. All distinct targets remain in metric denominators.

The archive source is linked as `vendor_archive/`; imported comparison helpers
and `src/` are copied unchanged. Launchers refuse existing output directories.

## Execute a fresh series

Use the existing pinned environment and the same prepared-data paths. The two
queues coordinate ownership of the GPU. Keep one BLAS thread per worker.

```bash
export PYTHONPATH=src
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
.venv/bin/python -m pytest -q experiments/planning_gain/test_backend.py experiments/planning_gain/test_planners.py
# Start each launcher in its own persistent terminal, from the project root.
.venv/bin/python experiments/planning_gain/launch_training.py
.venv/bin/python experiments/planning_gain/launch_planning.py
# After both queues have exit_code=0:
.venv/bin/python experiments/planning_gain/reference.py
.venv/bin/python experiments/planning_gain/audit.py
.venv/bin/python experiments/planning_gain/summarize.py --input outputs --output research/planning_gain
.venv/bin/python experiments/planning_gain/render.py --report research/planning_gain
```

Expected:40 training profiles,4 planner selections,8 extra factor fits,12 tests
and12 old-factor reference evaluations. `selected_tree` is the validation-selected
beam/MCTS configuration, evaluated once and reused as an alias. Its matched
`greedy_tree_reward` control uses the same reward, transition, width and discount.
The old `legacy_mcts` uses the previous article-formula implementation (not the
archive-native history-only model). New MCTS uses complete greedy continuation
to the remaining horizon; beam and MCTS can choose dot-based candidates. These
are explicitly new variants, not a claim that the article used this rollout.

The registered reward grid includes dot/cosine, unit/training-consistent
transition and eta0/0.1/1. Sequential greedy screens all12; the top2 reward settings
are passed to four beam and four MCTS configurations each. Plan-1 also compares
pre/post-transition scoring. Tie rules are fixed. No test score enters selection.

## Audit and rebuild locally

Download only JSON/JSONL evidence; factors and raw data stay on the server:

```bash
rsync -az --include='*/' --include='*.json' --include='*.jsonl' --include='exit_code' --exclude='*' \
  root@176.53.248.106:/root/work/mf-mdp-planning-gain/outputs/ outputs/planning_gain/server/
.venv/bin/python experiments/planning_gain/summarize.py \
  --input outputs/planning_gain/server --output research/planning_gain
.venv/bin/python experiments/planning_gain/render.py --report research/planning_gain
```

The server verifier checks checkpoint hashes too; the local verifier checks
transferred artifacts and permits absent `.npy` files. It independently recomputes
Recall/nDCG, verifies validation argmax choices and exact same user/target pairs
across methods and seeds. Paired bootstrap averages seeds per user before10000
resamples. There is no multiple-comparison correction. Latency is diagnostic
CPU wall time, excludes profile construction and is not a deployment benchmark.

The server audit additionally checks every prepared-input file against its manifest,
records shared source hashes, and computes the attainable metric ceiling on the
new test cohorts. These coverage diagnostics do not enter model selection.

The H14 processes encountered running were reversibly SIGSTOP-paused under the
owner's earlier instruction. PID/start-time identities are saved in server
`outputs/h14_paused_for_planning_gain.json`; these jobs must not be resumed silently.
