# Decision log

- 2026-12-16 — Add the missing direct tree/GRPO comparison after the owner
  identified the gap in the policy table. Use saved policy root IDs, targets and
  pools rather than the earlier 256-user planning cohort. Keep C3, factor seed
  17 and the existing depth-3/128-path/width-20 tree budget; no tuning. Evaluate
  deterministic controls once, and compare them to the three fitted policy
  seeds using paired user bootstrap. This remains an exploratory validation
  comparison of complete methods with different rewards, not GRPO-SIM.

- 2026-12-16 — Start study-v1 from `ials_fold_in.pdf`, `mf_mdp_plan.pdf` and
  `new_experiment/`. Preserve legacy reproduction semantics. Exact pair
  replacement uses delta=c_new-c_old and kappa=c_new*p_new-c_old*p_old;
  first standard-iALS acceptance is (alpha,1+alpha). Count duplicates before
  forming the RHS. Study Recall divides by all eligible targets, including cold
  and unretrieved items. Details: `research/deviations.md` and `research/EXECUTION.md`.
- 2026-12-16 — Complete 30 validation confidence runs (five dataset labels,
  LLN/GTS, seeds17/41/97), plus separate world-model, GRPO-LIST and outcome/MCTS
  pilots. No test evaluation or confirmatory hypothesis verdict. Public YAMBDA
  pilot and approximate VK slices were authorized; their scope is explicit in
  the report. J0 failed calibration, so no simulator-transfer claim is permitted.
- 2026-12-16 — The ill-conditioned 1,000-step audit exposed drift despite positive
  denominators. States initialized with condition number >=1e8 use a full
  positive-weight catalog solve for previews/commits; very large rank-one updates
  also rebuild. Keep the failed stress audit as `kernel_v1` and the corrected
  audit as `kernel_v2`. This is a numerical guard, not a quality-model selection.

- 2026-12-02 — H10 adapts ReCache-style multi-budget REINFORCE to chance-node
  MCTS using sequential Gumbel-Top-1 action/cutoff decisions. B counts every
  simulator transition call, including revisits; unique nodes are measured
  separately, with no free rollout. Start with disjoint randomized Env-S catalogs
  and known dynamics to isolate compute allocation. Shared frozen V_logging,
  UCT/uniform/untrained/budget-blind controls, exact DP evaluation, interpolation
  budgets and source-hashed server runs are specified in
  `docs/H10_BUDGET_ADAPTIVE_MCTS.md`. This is not yet a learned-MF result.

- 2026-12-02 — MF H9 audit found the historical negative rank-one precision
  update invalid for ~99% of inspected proposals. The new comparison explicitly
  uses a repaired negative-observation baseline (+0.5*alpha precision), identity,
  time-decay heuristic and positive-on-skip control. MF trains on engagements;
  all arms share the same real observer, learned heads and utility. Protocol,
  privileged quality control, depth-2/MCTS budgets and limitations are frozen in
  `docs/H9_MF_EXECUTION.md`. Restored the missing Python data package from the
  existing server copy and anchored dataset ignore/sync rules at repository root.

- 2026-12-02 — H9 Gate A finds Env-S already implements preference identity on
  observed skip; MF skip updates are not identity. Run a controlled Env-S ablation
  using existing MCTS, with S0=S1 and an explicitly named forced-positive control.
  Synthetic drift, response offsets, matched budgets, remaining-horizon handling,
  repeat semantics and inference limits are frozen in `docs/H9_EXECUTION.md`.
  This run does not establish a learned-MF result or finish the optional cooldown arm.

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
- 2026-12-27 — The supplied archive trains iALS factors but uses history-only, event-weighted
  user fold-in. Keep this A0 root separate from binary-history C0, the article's all-catalog
  root plus unit-addition transition, and exact iALS pair replacement. A first standard
  iALS positive replaces `(c,p)=(1,0)` with `(1+alpha,1)`, hence
  `deltaA=alpha*vv'`, `deltab=(1+alpha)*v`, not unit additions to both.
- 2026-12-27 — Compare all confidence states on identical previously validation-selected
  item factors; this isolates fold-in and transition semantics, not separately retrained
  MF objectives. Recover train-normalized historical strengths from the original public
  events and prove exact parity with the frozen splits. Clipped KuaiRec `watch_ratio>2`
  strengths are constant, so the C4-vs-C3 contrast is structurally unidentifiable there.
- 2026-12-27 — Return to cosine relevance for a bounded reproduction attempt. Use the exact
  restricted-action kernel including `W P² W'`, `W P u`, and `u'u`; updating only logits
  and leverages is insufficient for post-transition cosine. Fix a common at-most150-item
  pool and retain same-pool static/Plan-1 controls. The 500-user search group is nested
  within the full test group; paired comparisons must explicitly use the same users.
- 2026-12-27 — Keep original regularization in the primary confidence comparison. Separately
  calibrate fold-in lambda and alignment eta on seed0 validation only, then freeze them
  across all test seeds. This changes neither trained item factors nor target denominators.
  The MCTS expansion/leaf assumptions are explicit in `research/als_vs_ials/PROTOCOL.md`
  and `README.md`; numerical proximity to a published cell is not evidence that the
  article's relative planning gain has been reproduced.
