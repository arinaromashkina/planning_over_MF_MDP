# H6 x KuaiRec — decision-level validation of the tuned dual-channel fold-in on a fully-observed real dataset

**Status:** PRE-REGISTERED 2026-12-05, before any KuaiRec run.
**Line:** H6 (design doc `docs/H6_DYNAMIC_POSITIVE_NEGATIVE_MF_DESIGN.md`, workspace root;
report `outputs/h6/REPORT.md`). This protocol is stage **E5** of H6.

## 1. Why this stage exists

H6 verdict (2026-11-21): **SPLIT** — validation-tuned dual-channel fold-in (U4) is the
only significantly positive component (6/6 valid Env-C regimes), but:

- the effect was shown only in the controlled Env-C (30 items, d=16, synthetic dynamics);
- E4 (KuaiRand-1K real logs): FIXED configs did not transfer (U3 medrank 2322 vs 1878 for
  U0), and **tuned-U4 could not be honestly tuned on logs — no true J available**;
- KuaiRand exposure is sparse: most user-item pairs are unobserved, so sequential
  closed-loop evaluation on real outcomes is impossible.

KuaiRec (`big_matrix`) is the only available dataset that removes both blockers:

- the user x item matrix is **~fully observed** (every pair has watch_ratio + timestamp)
  => every shown item has a REAL observed response; there are no unexposed pairs to
  mishandle (the H6 critical rule is satisfied by construction);
- a policy's sequential recommendations can be scored by **replaying real observed
  outcomes** — a decision-level metric on real data, which doubles as an honest
  validation signal for U4 tuning.

## 2. Research question and hypotheses

**RQ:** Does U4 (dual-channel fold-in with (decay, alpha_minus) tuned on a validation
window) beat U0 (positive-only fold-in, the paper's rule) at the decision level on real,
fully-observed exposure data?

- **H-E5 (primary):** U4 > U0 in decision-replay return on the test window,
  paired CI95 over users excludes 0 (pooled over seeds).
- **H0:** U4 <= U0 or CI covers 0.
- Secondary contrasts (exploratory): U4 vs U3-fixed (does tuning matter on real data?),
  U1 vs U0 (recency; H6 says REJECTED), U2 vs U0 (signed fold-in), U4 vs Static
  (value of any sequential updating), greedy vs Plan-1 readout.

**Pre-registered verdicts:**
- SUPPORTED: primary contrast positive with paired CI95 excluding 0, and ranking
  Recall@10 non-inferior (paired CI95 lower bound >= -0.005 absolute).
- REJECTED: primary CI covers 0 or is negative.
- SPLIT: decision and ranking contrasts disagree in sign with significance.

## 3. Data and labels

> **Amendment 2026-12-05 (data audit, before any run):** the protocol originally said
> `big_matrix`. The KuaiRec release's `big_matrix.csv` is in fact the LARGE SPARSE log
> (12.53M rows, 7,176 x 10,728, 13.4% pair coverage, re-watches) — the fully-observed
> matrix is **`small_matrix.csv`** (4.68M rows, 1,411 x 3,327, exactly one row per
> pair). E5 uses `small_matrix`. Rows with missing timestamp/watch_ratio (182k, 3.9%)
> are dropped; valid pair coverage is then 95.7% (the paper's 99.6% counts rows with
> missing responses). No duplicate pairs exist, so the "keep first" rule is a no-op
> safety net. All other protocol clauses are unchanged.

- Source: KuaiRec `small_matrix.csv` (Zenodo record 18164998, downloaded 2026-12-05;
  Gao et al. 2022, "KuaiRec: A Fully-observed Dataset and Insights for Evaluating
  Recommender Systems"). Fields: user_id, video_id, play_duration, video_duration,
  time, date, timestamp (epoch seconds), watch_ratio.
- Native catalog (3,327 items; no top-K pool restriction — matches the paper's
  "KuaiRec uses its native catalog").
- Duplicate (user, item) pairs: none exist (audit); the loader keeps the FIRST
  observation as a safety net (no-op).
- **Label rule (fixed a priori):** y=1 if watch_ratio >= 1.0 ("finished");
  y=0 (observed negative) if watch_ratio < 0.5 ("skip"); the middle band [0.5, 1.0) is
  EXPOSED-BUT-AMBIGUOUS: it enters neither the positive nor the negative channel
  (ambiguity is not a negative — the H6 critical rule extended to soft labels).
  Sensitivity variant (secondary): tau_pos = 2.0 ("rewatched").
- Time: timestamps converted to DAYS (float) for decay; split by global time cutoffs.

## 4. Protocol

> **Amendment 2 (2026-12-05, after the 100-user smoke run, before the confirmatory
> run):** two additions, primary endpoint unchanged.
> (a) The U4 grid gains alpha_minus = 0, so validation can DISABLE the negative channel
> (the honest fallback to U0/U1); the smoke run showed the grid boundary (0.25) was
> selected, i.e. the optimum may lie at "off".
> (b) A secondary decision-replay variant with a FROZEN episode clock (state aged once
> to the test-window frontier, no within-episode aging) is reported alongside the
> primary real-timestamp clock. Motivation: the replay compresses ~13 test-window days
> into H=20 steps, so the primary clock ages decay arms by e^(-lambda * 13d) within one
> episode — a time-compression artifact that penalizes any decay>0 arm independently of
> the update rule's value. Both variants are reported; the primary remains the
> pre-registered real-timestamp clock.

- **Split:** global time split (GTS, matches the paper's stricter protocol):
  train = first 60% of the time range, validation = next 20%, test = last 20%.
- **Item factors:** iALS trained ONCE per seed on train-window positives (y=1 only —
  the paper's own positive-only procedure), then FROZEN and shared by all arms.
  Config: dim=16, alpha=10, lam=0.1, n_iter=15 (as E4). Seeds: 5.
- **Arms (update rules only; factors/reward/readout frozen across arms):**
  - U0 positive-only (paper baseline);
  - U1 positive-only + fixed recency, decay = 0.2/day (fixed a priori);
  - U2 signed fold-in (decay 0.2/day, neg_extra = alpha);
  - U3 dual-channel fixed (decay 0.2/day, alpha_plus = alpha_minus = 1);
  - U4 = U3 with (decay, alpha_minus) selected on the VALIDATION window only;
    grid decay in {0, 0.05, 0.1, 0.2, 0.4}/day x alpha_minus in {0, 0.25, 0.5, 1, 2, 4}
    (alpha_plus = 1; alpha_minus = 0 per Amendment 2), selection metric = validation
    decision-replay return;
  - reference (not in the verdict): Static (root-state top-H, no updates) and a
    hindsight Oracle (top-H by observed test outcomes) to bracket the achievable range.
- **Primary evaluation — decision replay (real outcomes):** per test user:
  - initial state = all the user's events with timestamp < test_start;
  - candidate set = items not consumed pre-test AND with an observed test-window
    outcome for this user (coverage ~99.6%; unobserved pairs are masked, never scored);
  - for k = 1..H (H=20): the frozen readout ranks candidates by cos(u, .); the top item
    is "shown"; its REAL observed test-window outcome (y, watch_ratio) is revealed;
    reward r_k = y; the tracker ingests Event(t = real pair timestamp, y);
    the item joins the consumed set;
  - J(u) = mean_k r_k. Secondary reward: watch_ratio clipped at 2.0.
  - Readout: greedy cosine (primary, transparent) and Plan-1 (secondary, the paper's
    planner; frozen config).
- **Secondary evaluation — next-positive ranking:** replay each user's test window in
  time order; at each y=1 event, rank it among not-yet-consumed items by cos(u, .);
  then ingest the event. Metrics: Recall@10, MRR@10, median rank.
- **Diagnostic — predictive response model (as E4):** logistic model on MF features,
  fit on train+val replay, scored on test replay (logloss/AUC/ECE). Diagnostic only —
  H6 established that predictive and decision metrics dissociate.
- **Statistics:** paired per-user differences vs U0, CI95 by bootstrap (2000 resamples),
  per seed and pooled over seeds (mean of per-seed deltas + bootstrap over the pooled
  per-user deltas, seed-averaged). Decision metric uses the same users across arms.

## 5. Threats to validity (documented, not hidden)

- Logged outcomes were generated under the logging policy's context (session position,
  co-watched items). Replay treats the observed (user, item) outcome as
  context-independent — the standard replay assumption; sequential context effects are
  NOT captured. This is the closest-to-true-J evaluation real logs allow.
- Each pair is observed once; an episode cannot re-show an item (consumed set), which
  matches the paper's consumed semantics but not real re-watch behavior.
- The dense matrix itself was collected under a near-exhaustive logging policy; users
  are not a random sample of Kuai users (dataset paper §3).
- watch_ratio thresholds are a labeling choice; the tau_pos = 2.0 sensitivity variant
  bounds the conclusion's dependence on it.

## 6. Artifacts

- `src/mf_mdp/data/kuairec.py` — loader (asserts schema, density, no duplicates).
- `experiments/h6/run_kuairec_foldin.py` — E5 runner (this protocol in the docstring).
- `tests/test_h6_kuairec.py` — loader + replay invariants (no-leakage, consumed masking,
  middle-band exclusion, determinism, oracle >= arms on synthetic dense matrix).
- `outputs/h6/kuairec_foldin.json` — raw results; `outputs/h6/REPORT_KUAIREC.md` —
  report with the verdict. Existing `outputs/h6/*` files are not overwritten.
