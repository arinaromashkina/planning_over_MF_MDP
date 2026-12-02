# H10: Budget-aware adaptive MCTS

Protocol frozen on 2026-12-02 before the full server run. This extends the
completed Phase-1 reproduction and Phase-5 controlled stochastic environment.

## Hypothesis and scope

A single scheduler trained across budgets can allocate stochastic planning
computations to improve true closed-loop return over UCT at equal simulator-call
budgets. The primary contrast is learned scheduler minus UCT, averaged equally
over B in {8,16,32,64} and unseen test catalogs. Budgets 24 and 48 test interpolation
without retraining. A separate learned budget-blind scheduler tests whether explicit
budget conditioning contributes. An untrained scheduler controls for the proposal
architecture and its built-in UCT prior.

Inspiration: [ReCache, arXiv:2606.06060v1](https://arxiv.org/abs/2606.06060),
sections 3.1-3.3, read on 2026-12-02. We transfer multi-budget policy-gradient
scheduling. Tree nodes do not exist in advance: sequential Gumbel-Top-1 sampling
replaces one-shot top-k over fixed diffusion steps. This is a new adaptation,
not a reproduction of ReCache's experimental results.

The first experiment isolates allocation in known-model randomized Env-S.
It does not evaluate MF posterior dynamics, learned response-model error, or real
users. Those are follow-up studies requiring a positive mechanism result or an
identified reason for failure. No new dataset is needed.

## Budget and shared search engine

B is **the number of stochastic simulator transition calls**, including revisits,
per recommendation decision. Exactly B calls are executed. This is deliberately
stricter than counting only newly allocated nodes: a revisit or a rollout is not
free. Unique decision nodes, simulations, cutoff calls, value lookups, depth
histograms, scheduler calls and wall-clock latency are recorded separately.
This changes the original suggestion's unique-node expansion budget and makes
the physical resource contract explicit. Equal B does not imply equal latency.

Each simulation starts at the root and samples response, termination and
assimilation. Chance nodes have distinct children keyed by action and resulting
state. A new child is evaluated by the frozen leaf model. Later visits can go
deeper. Sampled return-to-go is backed up as an incremental Q average. A hard
budget cutoff bootstraps the unfinished simulation; horizon/termination return
zero continuation. No uncounted stochastic rollouts are used. Actual episode
time is respected: later recommendations have less remaining horizon.

The learned scheduler chooses among available actions; at a visited non-root
node it may also STOP and use the leaf value. The root cannot STOP. Actions and
STOP use a linear softmax score with 36 features: Q, expected immediate utility,
visit count/exploration, relative Q, relative depth, remaining horizon, leaf
value, a STOP indicator and interactions with total/remaining budget. Its fixed
base scores are a UCT heuristic at temperature .7; STOP has a -1 logit offset.
Residual weights start at zero. Both train and evaluation use stochastic
Gumbel-Top-1 sampling. Evaluation randomness is explicitly seeded.

UCT uses c=1.4 and randomly ordered first visits to remove item-index bias.
Uniform samples actions uniformly (it is not a description of ordinary UCT).
All arms initialize unvisited action Q to expected immediate reward, so B=8
with ten candidates is defined without a hidden full-width warmup. Readout is
argmax Q over all candidates, including this prior for unvisited actions.
Each arm sees the entire same catalog and the same frozen V_logging.

## Training and held-out evaluation

- Five independent leaf/scheduler/search training seeds; two CPU workers,
  one BLAS thread each. No GPU is required by this NumPy implementation.
- Train: 64 worlds, IDs 1000-1063. Validation: 3 worlds, IDs 20000-20002.
  Test: 8 worlds, IDs 40000-40007. These world sets are fixed across seeds;
  test worlds never provide training labels or checkpoint selection.
- Each world perturbs Env-S affinities with Dirichlet concentration 60, item
  quality with Gaussian sd .08 clipped to [.05,.99], and shuffles item order.
  Response logit offset is sampled from {-1.5,0,+1.5}. These are experiment
  choices, not paper-reported parameters. H=6, gamma=.9; original fatigue,
  assimilation and termination rules remain. All methods permit repeats.
- Real initial state is uniform over the 12 mode/fatigue combinations, matching
  training. The historical initial state (0,0) is reported secondarily.
- Frozen leaf V_logging: ridge regression (penalty .1) on 30 continuous features,
  using Monte Carlo returns from 12,000 independent 0.3-epsilon-greedy logging
  trajectories. Random initial state/time provides support. Training RMSE is a
  fitting diagnostic, not held-out value accuracy. The labels are logging-policy
  returns, not optimal values. No state/catalog ID features or DP targets.
- Two learned schedulers per seed: budget-conditioned and budget-blind, each
  240 batches x 4 episodes. Each batch samples a train world, initial state and
  B uniformly from {8,16,32,64}. Four independent schedules share environmental
  random numbers. Reward is the real closed-loop discounted return with replanning
  at every step. REINFORCE uses the joint schedule log-probability score and a
  leave-one-out baseline. Adam lr=.01, gradient norm clip=5; no oracle imitation.
- Budget-blind removes total/remaining-budget features; search still enforces
  its hard budget. Both variants have identical training episode counts and
  initial random streams. This is an architectural ablation, not a fixed-B model.
- Validate at batch 0, every 40 batches and batch 240 on B=16,64, selecting
  highest mean exact true-policy J. An untrained checkpoint may legitimately win.
  Save both selected and final weights, validation curves and leaf coefficients.
- Test all six budgets for UCT, uniform, learned, budget-blind and untrained.
  Also evaluate myopic greedy, exact DP, and a 512-call UCT reference. The latter
  is approximate and can be worse than a lower-budget planner; only DP defines
  oracle regret. High-budget action agreement is diagnostic, not a reward.

Compile policies at all 72 time/state pairs, using disjoint seeded search RNGs.
Independent exact Bellman integration gives true expected return and regret.
Additionally run 1,000 paired simulated users per seed/world with common initial
states and response/termination/assimilation uniforms. Raw returns and policy
tables are retained. The shared leaf table is built once per compiled policy;
its setup time and number of predictions are reported separately from per-decision
search latency. This finite-state cache is a controlled-world convenience.

Primary CI: 2,000 paired crossed bootstrap draws independently resampling training
seeds and held-out worlds (worlds are shared across seeds). Exact evaluation
removes user Monte Carlo noise from the primary estimate. Support requires its
95% CI to be strictly positive; a strictly negative CI gives a negative result;
otherwise inconclusive. Per-budget/ablation CIs are exploratory without multiplicity
adjustment. A gain over UCT alone is not evidence that budget conditioning itself
helps: inspect learned-minus-budget-blind and learned-minus-untrained separately.
Five seeds and eight catalogs give limited inference; no universal guarantee.

## Verification and artifacts

Tests cover actual simulator-call accounting, B<N, remaining-horizon cutoffs,
discounted bootstrap, STOP progress, score gradients by finite differences,
Gumbel probabilities, budget-blind feature invariance, chance transition sampling,
agreement with the independent existing DP implementation, deterministic replay,
and training that cannot access training-world DP labels.

Entrypoint: `experiments/h10/run_budget_scheduler.py`. Launcher:
`scripts/run_h10_server.sh RUN_ID`. Each run rejects an existing output directory,
records source hashes, configuration, selected/final model checkpoints, per-seed
status and results, paired returns, action tables, final JSON and REPORT.md.
The launcher writes PID, protocol snapshot and exit code. Check both exit code
and final status before describing a run as completed.

Server execution details and outcomes are recorded in `H10_EXECUTION.md`.
