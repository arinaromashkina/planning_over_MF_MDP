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
- 2026-11-21 — H6 line (branch `h6/dynamic-user-embedding`, worktree `planning_over_MF_MDP_h6`):
  controlled-env protocol choices, all pre-results. (1) Horizon H=12 for H6 closed loops
  (Phase 5 used H=6): recency/forgetting arms need histories longer than a few steps to
  differ; filter-quality replay uses L=24. (2) Confidence of an OBSERVED skip (U2 negative
  stream): full confidence c=1+alpha by default (`neg_extra=alpha`), exposed as a dose in
  the ablation; `neg_extra=0` is the equality control vs positive-only (locked by tests).
  (3) U3 geometry: P from the positive channel; u_eff = normalize(u0 + a+ u+ - a- u-) with
  u0 = 0 (the no-information user vector under the eq. (2) convention). (4) U4 "adaptive
  decay" = (decay, alpha_minus) selected by closed-loop J on VALIDATION users (never eval);
  truly per-user online adaptation is undefined for cold-start eval users under this
  protocol. (5) consumed = every exposed item (shown items are never re-recommended),
  matching the Phase-5/H5 closed loop; catalog prior A_base = lam*I + V'V never decays.
  (6) Cold start: no popularity special-case (identical to the H5 closed loop; u=0 gives an
  index-order pool, the same for all arms). (7) Timestamps are episode step indices;
  exponential decay w = exp(-decay * age) applies to events only, never to A_base.
- 2026-11-21 (server stage, correction) — Env-C re-normalizes theta to the unit sphere after
  every step; with the default theta0=0 this makes any lam>0 a NO-OP (pure scaling cancels).
  Consequence: in ALL H6 regimes the "reversion" component never operated; the regime gradient
  is an alpha/kappa gradient. `reversion_only` (lam=0.25, theta0=0) is dynamics-equivalent to
  stationary and serves as a second stationary control (its cells confirmed the equivalence).
  A genuine reversion regime `reversion_anchor` was added: theta0 = e1 (non-zero fixed anchor),
  which does move theta (verified: dist(theta, e1) 1.41 -> 0.18 over 8 steps). This changes the
  interpretation of the E2 decomposition: assimilation_only and satiation_only are valid as
  designed; reversion_only is relabeled as a stationary control.
- 2026-12-05 — H6 stage E5 (KuaiRec, branch `h6/dynamic-user-embedding`): data and protocol
  choices, all fixed before the confirmatory run (protocol `docs/H6_KUAIREC_PROTOCOL.md`,
  Amendments 1-2). (1) Matrix: the release's `small_matrix.csv` is the fully-observed one
  (1,411 users x 3,327 items, one row per pair, 95.7% valid pair coverage); `big_matrix.csv`
  is the large SPARSE log (13.4% coverage) and cannot enforce "unexposed != negative" —
  E5 uses small_matrix. Rows with missing timestamp/watch_ratio (182k, 3.9%) dropped.
  (2) Labels: y=1 iff watch_ratio >= 1.0 ("finished"), y=0 iff < 0.5 ("skip"); the middle
  band [0.5, 1.0) is exposed-but-ambiguous and enters NO channel (ambiguity != negative);
  ambiguous items are still consumed and earn reward 0 in the replay. Sensitivity variant
  tau_pos = 2.0 run separately. (3) Decision replay as the primary metric: the fully
  observed matrix lets any recommended item be scored by its REAL observed outcome —
  the honest validation signal E4 lacked on KuaiRand. Episode clock: decay ages the state
  to the earliest still-pending candidate timestamp (monotone; real pair timestamps);
  Amendment 2 adds a frozen-clock robustness variant because the replay compresses ~13
  test days into H=20 steps (time-compression artifact penalizes decay arms). (4) U4 grid
  includes alpha_minus = 0 (Amendment 2) so validation can disable the negative channel —
  the honest fallback to U0/U1. (5) iALS (dim=16, alpha=10, lam=0.1, n_iter=15) trained
  once per seed on train-window positives only, frozen across arms; GTS split 60/20/20 by
  global time quantiles. (6) Fast replay engine `ArmState` replicates DynamicUserTracker
  channel statistics exactly (equivalence locked by tests) because the per-event tracker
  path is too slow for 4.5M-event replays. (7) Ranking replay ranks each real test
  positive among unconsumed items (1-based, optimistic ties); diagnostic logistic model
  on MF features uses 300 subsampled users, fit on train+val, scored on test.
