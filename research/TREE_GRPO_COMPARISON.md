# Matched comparison of tree search and GRPO — December 16, 2026

The owner identified a missing baseline in the policy table: tree search and
the trained list policy solve the same final recommendation task, but the
previous tree experiment used 256 KuaiRec users while the policy experiment
used 1,000. ML-1M also lacked a matched tree comparison.

Evaluate the existing C3 Plan1 and PlanK-study implementations on the exact
saved GTS validation roots, candidate pools and targets of the three GRPO runs:
481 ML-1M users and 1,000 KuaiRec users. Item factors remain at seed 17.
Read root IDs from artifacts; do not reconstruct a random subset by size.
Verify all three policy seeds share targets and pools, and require both static
rankings to match the saved policy controls exactly for every root.

No tuning: retain depth 3, 128 paths, width 20, gamma .95, eta .1, zero leaf
value and root-top-K readout. The deterministic baseline is evaluated once.
Bootstrap paired differences across users after averaging the three policy
seeds within each user. Add the measured methods to the existing policy table.

This compares complete methods, including their different reward definitions:
the tree uses cosine plus a stability bonus; GRPO uses logged Recall/nDCG.
It does not isolate a pure optimizer effect or evaluate GRPO inside a world
model. Test remains unopened. Preserve previous experiment artifacts.

Runner: `experiments/study/run_tree_grpo_comparison.py`. First verify a ten-user
smoke run for each dataset, then evaluate the full cohorts and independently
recompute metrics from saved rankings. Record final paths and results below.

Both ten-user smoke runs passed: 40 independently recomputed metric rows per
dataset, maximum absolute errors 2.8e-17 / 1.1e-16, 11 artifact hashes each.
The 24 existing iALS/planning tests also passed locally. Full evaluation runs
from a frozen source snapshot under
`outputs/study/tree_grpo_matched_20261216/source` on the compute server.
Queue PID at launch: 13925. Two independent dataset workers; one BLAS thread
each. Per-run status, logs, manifests and queue exit code are preserved there.

## Verified result

Both full runs finished with exit code 0; queue elapsed time 308 seconds.
Independent verification recomputed 1,924 ML-1M and 4,000 KuaiRec metric rows;
maximum absolute error was 4.45e-16. Static rankings matched all three saved
policy seeds for every user. All 22 declared output hashes were checked again
after downloading the run directory to local `outputs/study/`.

Recall@10 multiplied by 100, on the matched cohorts:

| Method | ML-1M | KuaiRec |
|---|---:|---:|
| iALS-dot | 5.723 | 1.400 |
| One-step selection | 3.550 | 0.625 |
| MCTS, depth 3 / 128 paths | 4.007 | 0.624 |
| SFT | 3.331 | 2.661 |
| GRPO-Recall | 4.189 | 2.729 |

GRPO-Recall minus MCTS, paired 95% user-bootstrap intervals in percentage points:

- ML-1M Recall: +0.182 [-1.061, +1.400]; no established improvement.
- ML-1M nDCG: +2.358 [+1.139, +3.632]. iALS-dot still exceeds both methods.
- KuaiRec Recall: +2.105 [+2.018, +2.191].
- KuaiRec nDCG: +32.407 [+31.065, +33.796]. SFT already accounts for most
  of the improvement over the fixed tree; the incremental GRPO effect is smaller.

Reproduce on the compute server, using a fresh output directory for each run:

```bash
PYTHONPATH=deps:src OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  /root/work/mf-mdp-h14/.venv/bin/python experiments/study/run_tree_grpo_comparison.py \
  --batch outputs/study/stage2_20261216 --dataset ML-1M \
  --out outputs/study/tree_grpo_new/ML-1M
# Repeat for KuaiRec. The recorded batch additionally stores queue exit metadata.
```

Export the downloaded, completed batch and rebuild the report:

```bash
python3 experiments/study/summarize_tree_grpo_comparison.py \
  --batch outputs/study/tree_grpo_matched_20261216
bash research/paper/build.sh
```

The exported CSVs, coverage and source hashes are in `research/report/tree_grpo/`.
