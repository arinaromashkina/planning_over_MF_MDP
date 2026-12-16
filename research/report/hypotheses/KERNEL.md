# K01–K03: mathematical and performance status

K01 and K02 functional checks pass in float64. K03 performance curves and
float32 serving verification remain incomplete; no speedup claim is made.

The audit uses dimensions 1, 2, 8, 32, 64; seeds 17, 41, 97; 100 random
catalogs for each combination; seven sequential replacements per catalog.
It independently reconstructs catalog weights and solves the normal equations.

| Audit category | Cases | Maximum absolute error in P | Maximum absolute error in u |
| --- | ---: | ---: | ---: |
| Well-conditioned replacements | 10,500 | 1.2213e-15 | 3.7470e-15 |
| 1,000-step regular sequences, three seeds | 3,000 updates | 3.0212e-13 | 1.9621e-11 |
| Ill-conditioned sequences before the guard | 3,000 updates | 58,214.7 | 383.128 |
| Ill-conditioned sequences after the full-solve guard | 3,000 updates | 0 relative to the reference | 0 relative to the reference |

Maximum self-shift error in regular replacement tests is 6.6614e-15. The initial
random tests have condition numbers below 27.7. The regular long sequences
reach about 2,488. The ill-conditioned systems reach about 4.06e12.

The first stress run exposed accumulated rank-one error despite positive
denominators. The fix excludes states initialized at condition number >=1e8
from the fast path and rebuilds on each preview/commit. Each ill-conditioned
stress sequence consequently performs 1,000 full commit rebuilds. The direct
solve's own inverse residual can still reach 2.93e-4 in this pathological regime;
matching that reference does not imply exact arithmetic or accurate identification
of a nearly singular model. These cases are not evidence of a fast-kernel speedup.

Additional tests cover fixed C1 confidence, branch isolation, stale factor/parent
versions, repeated positive events, cancellation, negative-to-positive replacement,
the 3/19 dislike example, target denominators, complete timestamp groups,
outcome masks and one-step expectations. All scientific validation outputs
retain their original code hashes. The numerical fix has its own `kernel_v2` run.

Artifacts: `outputs/study/kernel_v1/` and `outputs/study/kernel_v2/`.
