# Decision log

Format: date — decision — context/assumption — consequence.

- 2026-11-11 — Reproduction targets the paper text of arXiv:2607.02115v2 (6 pages, incl.
  appendices A/B). The paper does NOT report MF hyperparameters (d, alpha, lambda, iterations),
  LLN holdout count n, or planner hyperparameters (gamma, eta, c_uct, expansion width, #simulations).
  These must be chosen by us and recorded here; paper-reported values are used verbatim wherever
  they exist.
- 2026-11-11 — Reward formula is the paper's eq. (8): `r(s,a) = sim(u,v_a) + eta * 1/(1+|Delta_s(a)|)`
  (SUM form). The workspace AGENTS.md summary describes a product form `sim * (1-|Delta|)`; that
  is an error in the summary — the paper's sum form is authoritative.
- 2026-11-11 — UCT prior per paper eq. (10): `Q + c_uct * sqrt(log N(s) * (2 + cos(u_s,v_a)) / (N(s,a)+1))`.
  AGENTS.md's `2*c_uct*sqrt(U_i*logN/N)` rendering is imprecise; eq. (10) is authoritative.
- 2026-11-11 — Fold-in convention per paper eq. (2): the per-user precision sums over ALL catalog
  items; unobserved items contribute baseline confidence c=1 with preference p=0. Consequence:
  `A = lam*I + sum_all c_i v_i v_i^T` can be computed as `lam*I + V^T V + alpha * (V_H^T V_H)` where
  V_H are embeddings of the observed history; same factorization on the item side during ALS training.
- 2026-11-11 — Paper eq. (13) transition semantics: the optimistic fold-in layers a NEW
  unit-confidence observation on the baseline, b+ = b + v (NOT the naive re-fold b + (1+alpha)v
  that adding the item to history under eq. (2) would give). Precision A+ = A + vv^T matches a
  re-fold, the user vector does not. Test `test_fold_in_paper_semantics` locks this in.
- 2026-11-11 — Leverage regime: for isotropic item embeddings, A ≈ (n_items/d)·||v||^2·I in the
  typical direction, so ell = v'Pv ≲ d/n_items (ML-1M d=64: ~0.017). |Delta_s| ~ 1e-2 makes the
  alignment term eta/(1+|Delta_s|) nearly constant — Plan-1 degenerates to cosine static ranking.
  Whether the paper operated in a higher-leverage regime is unknowable from the text (MF HPs
  unreported); our HP search must acknowledge this structural bound.
- 2026-11-11 — Item-solve bug found and fixed during validation: consumer indices for the item
  ALS block were read from the wrong column of the swapped pairs array (used item ids as user
  row indices). Objective now decreases monotonically under alternation; 12/12 tests green.
- 2026-11-17 (H2) — "SASRec" operationalized as a causal GRU encoder over events
  (a_{t-1}, y_{t-1}, dt) with response/hazard heads on [h, e_a, h*e_a] and a next-item
  readout W_r h; NumPy full-BPTT (analytic gradients, finite-difference checked).
  Rationale: keep the stack CPU-reproducible; the hypothesis concerns state CONTENT
  (order/feedback/action conditioning), not attention; negative controls are
  architecture-agnostic. (docs/H2_HYBRID_SEQUENTIAL_STATE_DESIGN.md §1.3)
- 2026-11-17 (H2) — Shared reward for all factorial arms: r_hat = p_hat(y|s,a) *
  q_hat_a * max(cos(u_state, emb_a),0) * (1-kappa*f); q_hat = engagement-shrunk
  empirical per-item rate from TRAINING logs (shrink 5), NOT the env's true q —
  strictly less leaky than the Phase-5 Env-C convention (true env.q), identical
  across arms; kappa taken from env config (shared). Oracle = true-theta greedy
  (Phase-5 convention). Cold-start pool: q_hat top-L fallback.
- 2026-11-17 (H2) — MF state rebuild from observed history folds ALL shown items as
  positives (user_state convention, same as Phase-5 Env-C); the stochastic MF
  transition INSIDE planning uses Phase-5 T1 weighted fold-ins (engage (alpha,1+alpha),
  skip (-0.5*alpha,0)); sequential part always steps the GRU with the true observed y.
- 2026-11-17 (H3) — "Transformer as action generator" operationalized as SASRec proper
  (PyTorch 2.15 in .venv, CPU/MPS): causal MHSA, learned positional embeddings, pre-LN
  blocks, full-softmax next-item CE with tied embeddings (catalog 3.4k -> full softmax
  cheap, no sampling bias). Left-pad to maxlen; pad keys masked; loss masked to real
  inputs (stricter than the reference: all-pad positions never predict the first real
  item); all-pad query rows zeroed post-softmax (NaN guard). HPs: d=64 (matches MF),
  2 blocks, 1 head, maxlen 200, dropout 0.2, Adam 1e-3 (0.9, 0.98), early stop on
  validation next-item Recall@10. Torch is optional: import-guarded inside
  mf_mdp.proposal only. (docs/H3_LEARNED_ACTION_PROPOSALS_DESIGN.md §1.3, §2.1)
- 2026-11-17 (H3) — Pool-restricted Plan-K: root pool C_t from a proposer (MF exact
  top-M cosine / SASRec top-M / union / MF+rho-random); expansion, leaf value AND
  readout tail all stay inside C_t \ consumed(path) — "MCTS ищет только внутри C_t".
  INSIDE C_t the paper's exact top-l cosine rule still picks the expansion set at each
  node (branching factor = expansion_width preserved): per-sim fold-in work identical
  to the unrestricted planner, so the pool-vs-full compute comparison is fair.
  Implemented as a mirrored planK_topk in mf_mdp/proposal/planning.py so existing
  planning modules stay untouched. Planner oracle = first action of the UNrestricted
  full-catalog Plan-K (n_sim=100): the planner's own argmax, not a true-reward optimum.
  J(pi) = raw eq. (8) discounted return of the recommended slate rolled out in the
  MF-MDP model (unnormalized rewards).

## H14 (2026-12-07/08) — Representation sufficiency for planning

- Line H14 registered in workspace `docs/H14_REPRESENTATION_SUFFICIENCY_DESIGN.md`;
  branch `h14/representation-sufficiency`, worktree `planning_over_MF_MDP_h14`
  (based on h2 tree f33423f — fullest: envs/sequential/planning/data).
- Env-F design AFTER two pilot gates (both findings precede any main run):
  1. Pure satiation-recovery with STATIC taste has ZERO greedy-vs-optimal tension
     (plan1-true == greedy-true to 4 decimals at tau=3 and tau=8, J=0.3104):
     the dynamics are separable across substitute categories, myopic is near-optimal
     (same failure mode as H1's Env-P pilot). -> added taste assimilation
     (investment): consumption moves taste toward the consumed category.
  2. Weak assimilation (alpha 0.12) + harsh termination (c0=-2, c1=3) makes
     investment suicidal: steering trajectories lose -0.12..-0.52 (cold-start
     engagement ~0.15 throttles the investment rate below the session lifetime).
     -> recalibrated: eng_a 6->3 (cold-start p ~ 0.42), alpha_pos 0.3->0.4,
     termination (-3, 1.5). Result: MCTS-true beats greedy-true by +0.058..+0.123
     (4 users, nsim=64/depth=10) — planning headroom exists and is large.
  3. Oracle/planner candidate pools must include top-quality categories
     (q_cats=2; behavior_candidates gains a q_cats argument) — greedy pools by
     (t - beta*s) never contain cold high-q investment targets.
- Response/hazard logistics are fit on STANDARDIZED features; the affine map is
  folded back into raw-space weights (pilot: unstandardized lr=0.5 logistic gave
  ECE 0.43 / log-loss 1.75 — worse than constant).
- Cell cache keys include every env dynamics parameter (a stale-key bug swapped
  catalogs across dynamics arms until 2026-12-08).
- E14-1 eval mid-run switch (2026-12-08, ~20:20 server): the sequential per-user
  evaluator was bandwidth-bound at N=200k (~2 h/job). Replaced greedy/plan1 with a
  lockstep batched evaluator (one (N x d)@(d x 3B') GEMM per step-batch over B=128
  alive users; per-(user, episode) RNG streams). Verified against the sequential
  path on the smoke cell: |dJ| <= 0.003 (mf 0.3774 vs 0.3766; mf_fatigue 0.6153
  vs 0.6125) — within seed noise. Jobs finished BEFORE the switch keep their
  sequential numbers (pairing by user/episode index unaffected). planK stays
  sequential (tier-B, 3k users). Grid re-launched with skip-existing.
- OOM post-mortem (2026-12-09): the first batched evaluator built the score
  matrix for the WHOLE pool chunk (5000 users x 200k items x 3 heads x 4 B =
  12 GB) — global OOM killed the tmux grids. Fixed by sub-blocking at 128
  users (S <= 307 MB). The block rewrite initially introduced an alive-index
  misalignment (flatnonzero indices vs positions) that silently degraded J
  (0.33 vs 0.62 on the smoke check); caught by the distribution check against
  the sequential path, fixed, and the corrected blocked evaluator reproduces
  the sequential smoke numbers exactly (mf 0.3774 vs 0.3766; mf_fatigue
  0.6153 vs 0.6125).
- GPU port (2026-12-10, owner question on idle L4): the whole line was CPU-only
  per the repo's NumPy convention, leaving the L4 idle while ~55 TFLOP/job of
  catalog scans ran on 2-4 vCPUs. torch 2.14.1+cu126 installed (only CUDA index
  with Python 3.14 wheels); GPU-resident policy step (mm + feature adds +
  sigmoid + top-k on L4; only actions/candidates downloaded), single-state scans
  via _gpu_mm_fn for planK. dtype fix at upload (e_coeff is float64, GPU f32).
  CPU fallback intact (tests 14/14). planK remains Python-sequential MCTS, so
  its wall time is still hours (GPU accelerates scans only). Jobs after this
  switch used the GPU step; numbers are identical up to float32 rounding.
- Server watchdog + queue order (2026-12-16): tmux sessions on adrianna were
  repeatedly reaped without a reboot (0 MiB GPU on check). Replaced tmux with a
  server cron watchdog (experiments/h14/watchdog.sh in /etc/cron.d/h14-watchdog,
  every 10 min + @reboot, setsid+nohup, non-blocking flock per grid). run_grid.py
  now runs all greedy/plan1 and oracle jobs BEFORE planK so a 4-5h sequential
  MCTS job never blocks fast results behind it.
