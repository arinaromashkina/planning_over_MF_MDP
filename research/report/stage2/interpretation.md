# Interpretation of the completed stage-two validation batch

All 18 runs finished successfully at 10:41:27 Moscow on December 16, 2026,
after 99.5 minutes. Every run passed its independent artifact/metric verifier.
H14 remains stopped; no training was active at the 12:27 Moscow inspection.

These are validation findings. The three seeds vary model initialization and
sampling; item factors remain fixed at seed 17. User-bootstrap intervals
condition on these fitted models and do not estimate factor-seed uncertainty.
No test set was evaluated and no multiplicity-adjusted confirmatory claim is made.

## Findings worth following up

1. **Offline GRPO now improves on SFT in both GTS datasets.** ML-1M Recall@10
   rises from 0.033311 to 0.041889; paired difference +0.008578, descriptive 95%
   interval [0.004579, 0.012957], 481 users. KuaiRec rises from 0.026605 to
   0.027287; difference +0.000682 [0.000456, 0.000907], 1,000 users. All six
   policy runs completed 200 collections for each RL method.

2. **The stronger baseline changes the conclusion.** On ML-1M, Static-dot
   reaches Recall@10 0.057225 and exceeds GRPO by 0.015336. On KuaiRec, GRPO
   exceeds Static-dot (0.014000). GRPO also exceeds REINFORCE here, but GRPO
   uses two optimizer passes per collection and REINFORCE one; this is a
   matched-trajectory-budget comparison, not an isolated algorithm effect at
   equal optimizer steps. SFT-extra is worse than SFT; additional training
   alone is not beneficial under this schedule.

3. **Event order has a validation signal on KuaiRec/GTS.** User-macro LogLoss
   is 0.523318 for GRU, 0.527377 for parameter-matched Set20 and 0.526247 for
   shuffled-history GRU. GRU minus Set20 is -0.004059 [-0.006707, -0.001384];
   GRU minus shuffled history is -0.002928 [-0.004732, -0.001186], 256 users.
   LLN does not reproduce this ordering: its intervals include zero and only
   199 response events from 91 users remain. This is a prediction result,
   not evidence that deeper planning is beneficial.

4. **Adding iALS leverage did not improve response prediction here.** X1
   versus X0 increases GTS user-macro LogLoss by 0.004733 [0.002547, 0.006971].
   The explicit self-shift feature improves X2 versus X1 on fresh pairs, but
   does not establish an independent information source beyond the inputs
   from which it is computed.

5. **Outcome sampling and deeper search still lack a clear LIST gain.**
   Binary minus optimistic GTS Recall is +0.000025 [-0.000068, 0.000124].
   C3 PlanK minus Plan1 is -0.000066 [-0.000267, 0.000083], 256 users.
   LLN Recall differences are exactly zero in these comparisons. This applies
   to the tested policies and budgets, not all outcome-aware planners.

## Limits that still block broader claims

- Primary judge J0 fails ECE<=0.05 in all six runs: approximately 0.073 on GTS
  and 0.10 on LLN. J1 passes on GTS but was registered as a secondary judge;
  replacing J0 after inspecting V would change the experiment. No independent
  simulator-transfer claim is justified.
- GTS third-step prediction grew to 223 windows from 125 users. The analytic
  model has lower LogLoss than the neural model in this setup, but analytic
  response probabilities are calibrated and neural probabilities are not.
  LLN has only two windows from one user: its apparent zero-width bootstrap
  interval in the initial live report was not inferentially meaningful and
  is now suppressed. H07 noninferiority is not declared.
- Actual eligible policy training roots were 1,277 on ML-1M and 834 on KuaiRec,
  below the configured cap of 2,048. Respectively 27.1% and 50.4% of training
  roots have no target in the candidate pool; sparse group rewards remain
  a practical training limitation.
- Saved timings isolate policy/search work and do not establish end-to-end
  serving speed. The batch covers KuaiRec and ML-1M; it does not fix the
  YAMBDA/VK pilot-size and temporal-coverage limitations.

Next priorities are an independently registered judge/calibration revision,
an optimizer-step-matched GRPO control, and replication of the order effect
on a broader exposure dataset. These require new run identities; completed
artifacts and the frozen stage-two source snapshot remain unchanged.
