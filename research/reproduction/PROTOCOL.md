# Replication diagnostics: arXiv:2607.02115v2

Frozen first batch, 2026-12-16. Target: the article's Tables 1 and 2, **not**
the different tables in the supplied archive. These are diagnostic experiments,
not an exact replication claim. No settings are selected by distance to test
numbers in the article. Existing study/GRPO experiments remain separate.

## Sources checked

- https://arxiv.org/pdf/2607.02115v2, six pages, title *Planning over
  Matrix-Factorization MDPs for Candidate Generation*. PDF SHA256:
  `7d155351d90a69d230753dc8d3defd5a3daaf388a9d03d6f5f146f9c3a6251c9`.
- Public arXiv source archive, https://arxiv.org/src/2607.02115v2, SHA256
  `92ba5bd512d9522e84e9a2bbd40233b5368b9824f1d2f4a5c9315aacea920669`.
  Contains main.tex, references and figures, no experiment configs or code.
  All 200 numerical table cells (including repeated cosine rows) were checked
  programmatically against `paper_targets.csv`. That CSV stores 40 distinct
  protocol/dataset/method rows; repeated Table2 cosine entries refer to Table1.
- Owner-supplied `PlanMCTSALS 9.zip`, SHA256
  `b8799b89a74ff6864ab47cde90028cdc62aed7c9a3162678e49047fb3d3667ef`.
  Its official relationship to the paper has not been established. It contains
  a different 38-page Russian document, `ALSPlanningTS.pdf`, code and results.
- Locally extracted sources and PDFs: `outputs/author_reproduction/` (ignored).

## What is actually specified

Table 1: five datasets, LLN and GTS, Static-dot / Plan-1-cos / Plan-K-cos,
Recall@10 and binary nDCG@10, mean and standard deviation over three seeds.
Table 2: Plan-1 dot versus cosine. Factors are shared between methods; planner
hyperparameters are selected on validation. ML-1M positive: rating >=4;
YAMBDA: listens with played ratio >=.8; VK/YAMBDA candidate pool: top5000.

The article omits LLN n, GTS cutoff dates, evaluated user counts, factor
hyperparameters, exact KuaiRec threshold, VK slice identities, seeds, selected
planner hyperparameters and the formula for the closed-form leaf value.
It also leaves a Plan-1 ambiguity: eq.8 uses current-state relevance, whereas
§3.1/4.1 describe scoring after fold-in. Both readings are evaluated separately.

## First batch: MovieLens-1M

No additional downloads or representation models required. Eighteen jobs:
3 seeds {0,1,2} x 3 split choices x 2 fixed factor profiles.

- LLN-1: last one positive for test, preceding one for validation.
- LLN-5: last five positives for test, preceding five for validation. Five is
  suggested by archive code, **not reported in the article**.
- GTS: global positive-event timestamp quantiles .8/.9, assigning entire ties
  to the earlier interval. These are our assumptions, not recovered cutoffs.
- At least three training positives to evaluate a user. All available training
  events, including non-evaluation users, train factors. No test/validation
  event trains factors. Binary feedback; ML-1M has no user-item duplicates.
- Validation root = train history. Test root = train + validation history;
  factors stay frozen. Native catalog, no top100 restriction, no sampled
  negatives. Items with no training positives have zero factors and cannot be
  recommended; their eligible targets remain in the Recall denominator.
- LLN ties use original file order. This is not a strictly separated timestamp
  protocol; GTS is. No minimum item-support filter is imposed.
- Legacy factor profile: d64, alpha40, lambda1, 20 iterations, init scale .05.
  Archive-inspired profile: d48, alpha40, lambda.1, 10 iterations, init scale .01.
  The archive's scripts use the latter on other datasets, not published ML-1M.
- Shared factors support two state conventions: article eq.2 (all-catalog
  baseline confidence plus alpha on positives); archive history-only unit-weight
  ridge solve. The latter is a diagnostic ablation, **not article eq.2**.
- Static dot and cosine, Plan-1 with pre/post relevance and dot/cosine. For each
  Plan-1 variant, eta in {.1,1} is selected on validation user-mean nDCG; ties
  prefer .1. There is no selection between split/profile/state conventions.
- Metrics use all eligible targets: Recall=hits/|targets|; nDCG has binary gain,
  log2 discounts and IDCG for min(10,|targets|). Old capped Recall is exported
  with an explicit diagnostic label only. For GTS it can differ substantially.
- Sampling diagnostic: archive notebook and dataset script evaluate **150
  randomly selected users**, shuffling with the factor seed. The article does
  not report cohort size. Export full-cohort results plus fixed150 and
  seed-varying150 subsets from the same saved rankings; report all, select none
  by proximity to paper numbers. These are evaluation subsets, not retraining.
- Descriptive paired intervals: average each user's metric difference across
  three factor seeds, then bootstrap users 5,000 times (seed20261216). Export
  95% percentile intervals, without multiplicity correction or significance
  stars. These are exploratory diagnostics, not the paper's Wilcoxon analysis.
- Save per-user rankings, target sets, factors, source/data hashes and status.
  No testing against the article's target numbers is used as a selection rule.

## Tree diagnostic following the first batch

Use the same frozen factors and roots as the static/Plan-1 controls. Isolated
implementation in `mf_mdp.reproduction`, not a silent change to historical runs.
Article eqs.5–8,10: unit additive transitions, pre-action cosine reward,
cosine-prior UCT and discounted return-to-go. Fresh cosine candidates at every
node. Read out a Q trajectory, then a state-updating greedy tail if necessary.

Unreported implementation choices: exact retrieval, lazy child construction,
one-step max reward as leaf, terminal leaf zero, normalized reward
(r+1)/(2+eta), deterministic item-ID ties and explicit first visits. Log actual
searched path length and padded tail. Initial diagnostic budget:128 simulations,
width20, horizon10, gamma.95, c_uct.3; eta from pre-cos Plan-1 validation choice.
This fixed initial budget is **not a recovered or validation-optimized paper
setting**. Tree subset results must be compared to controls on the identical
subset and must not be presented as a full-table replication.

## Archive discrepancies

| Component | Article | Supplied archive | Consequence |
|---|---|---|---|
| State | All-catalog confidence, eq.2 | Unit ridge on history only | Different geometry and update strength |
| Reward | Pre-action similarity, eq.8; Plan-1 text ambiguous | Posterior dot + alignment | Different objective |
| Expansion | Neighbors of current user; metric unspecified | FAISS inner product | Cosine retrieval is an explicit assumption |
| Backpropagation | Discounted return-to-go | Mean simulation scores | Different tree values |
| Readout | Q trajectory in Fig.1; readout tuned in §4.1 | Default blend of root dot and visits | Different returned list |
| Splits | LLN and GTS, validation tuning | Last5, no separate validation | Archive cannot reproduce GTS as supplied |
| Datasets | ML-1M, YAMBDA listens, two VK slices | ML-100k notebook, YAMBDA likes, one VK slice | Different data/targets |
| Session model | Not used in Tables1–2 | CatBoost trained on full interaction frame | Heldout leakage in that archive branch |

The old study tree used depth3/root-topK and a fixed personal pool. It is not
the article's horizon10 Q-trajectory implementation either. GRPO does not take
part in this reproduction batch.
