# Study v1 decisions (registered before any new test evaluation)

Sources: `ials_fold_in.pdf`, `mf_mdp_plan.pdf`, and all 19 files in `new_experiment/`.
The requested extension uses pair replacement, not the historical additive observation.

- Keep the historical reproduction and its outputs intact. New code is under
  `src/mf_mdp/study` and `experiments/study`. Existing 107 tests passed on 2026-12-15.
- Store raw run artifacts under git-ignored `outputs/study/` instead of `runs/Axx`.
  Owner IDs, source hashes and input provenance remain in each manifest.
- Use new study Recall = hits / number of all unique eligible targets. The legacy
  helper uses min(number of targets, K); it is not used by this study.
- Train C3 with aggregated positive counts. The legacy positive-event trainer
  repeats the RHS baseline for duplicate pairs and is not reused for counted data.
- Start with validation only: F/L/V/T, F=60% of the training window; LLN=5+5
  positive holdouts with complete time groups; GTS=80/90% global cutoffs when no
  official chronological split exists. Keep all observed events in exclusion masks.
- Primary configuration: d=64, lambda=.1, alpha=4, 15 ALS iterations, K=10,
  common C3 cosine top-100 pool, Plan-1 evaluated at the root, eta=.1.
  Compare C0/C1/C2/C3/C4 and the C3-bin control on the same factors.
- C4 uses clipped positive strength divided by its mean on F. ML-1M strength is
  rating/5 (rating intensity, not watch duration). Missing strength defaults to
  the F mean. Hypothetical positive strength is one after normalization.
- Pilot roots: at most 1,000 validation users, selected with seed 2026, shared
  across methods and training seeds. Initial pilot seed=17; full study seeds
  17,41,97. Validation contrasts are descriptive, never confirmatory test evidence.
- Full-catalog controls accompany common-pool C3 Static/Plan-1 dot/cosine, since
  the shared cosine pool can favor cosine. Cold targets remain in denominators.
- Source acquisition authorized by the owner: public YAMBDA and explicitly
  labeled approximate VK slices. Do not label approximate slices exact replicas.
- The registry contains all 230 inventory cells. A missing run is not a zero
  effect or an unavailable scientific hypothesis. Track those statuses separately.
- ML-1M and YAMBDA listens do not establish an exposure denominator: no primary
  response/SIM claims from these data. KuaiRec has observed watch outcomes but no
  explicit dislike. Verify each VK file and duration join before enabling D/W.
- Test remains unopened until the applicable models, cohorts, statistical families,
  artifact checks and analysis plan have been frozen. No tuning on T.

## Numerical contract

The primary kernel runs in float64. Well-conditioned checks use atol=1e-10,
rtol=1e-8. Unsafe denominators trigger a full double-precision rebuild rather
than clipping. Negative weights and stale previews are errors. Float32 serving
and end-to-end speed claims require separate checks and are not assumed.
