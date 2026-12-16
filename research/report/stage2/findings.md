# Expanded study: completed validation results

Verified runs: 18 / 18.

Queue completed at 2026-12-16T07:41:27.106989+00:00; elapsed 99.5 minutes. All child and verification exits were zero. No jobs remain active in this queue.

[Interpretation and limitations](interpretation.md)

All results use V only. Factors are fixed at seed 17; repeated seeds vary model training/sampling. Intervals are nominal descriptive paired-user bootstrap intervals, not confirmatory tests.

## World models

| protocol | model | logloss |
| --- | --- | --- |
| GTS | A-analytic.step3 | 0.586439 |
| GTS | A-wide | 0.539730 |
| GTS | B-GRU | 0.523318 |
| GTS | B-shuffle | 0.526247 |
| GTS | C-neural.step3 | 0.670852 |
| GTS | C-static.step3 | 0.672700 |
| GTS | J0 | 0.607352 |
| GTS | J1 | 0.567943 |
| GTS | Q0 | 0.693444 |
| GTS | Qdot | 0.642431 |
| GTS | Set20 | 0.527377 |
| GTS | X0 | 0.537087 |
| GTS | X1 | 0.541820 |
| GTS | X1-fresh | 0.541820 |
| GTS | X2-fresh | 0.539191 |
| LLN | A-analytic.step3 | 0.617399 |
| LLN | A-wide | 0.569184 |
| LLN | B-GRU | 0.538390 |
| LLN | B-shuffle | 0.535346 |
| LLN | C-neural.step3 | 0.744640 |
| LLN | C-static.step3 | 0.687152 |
| LLN | J0 | 0.603209 |
| LLN | J1 | 0.550030 |
| LLN | Q0 | 0.680318 |
| LLN | Qdot | 0.584663 |
| LLN | Set20 | 0.535687 |
| LLN | X0 | 0.550874 |
| LLN | X1 | 0.553457 |
| LLN | X1-fresh | 0.553457 |
| LLN | X2-fresh | 0.555572 |

## Judge calibration

| protocol | seed | model | ece | logloss | raw_logloss | events | gate |
| --- | --- | --- | --- | --- | --- | --- | --- |
| GTS | 17 | J0 | 0.072947 | 0.600209 | 0.624114 | 9521 | False |
| GTS | 17 | J1 | 0.039433 | 0.567870 | 0.581880 | 9521 | True |
| LLN | 17 | J0 | 0.101289 | 0.525021 | 0.505504 | 199 | False |
| LLN | 17 | J1 | 0.113960 | 0.499815 | 0.473436 | 199 | False |
| GTS | 41 | J0 | 0.072856 | 0.600689 | 0.626354 | 9521 | False |
| GTS | 41 | J1 | 0.044139 | 0.568102 | 0.580014 | 9521 | True |
| LLN | 41 | J0 | 0.109700 | 0.526899 | 0.506212 | 199 | False |
| LLN | 41 | J1 | 0.118512 | 0.513310 | 0.488808 | 199 | False |
| GTS | 97 | J0 | 0.074040 | 0.603006 | 0.627188 | 9521 | False |
| GTS | 97 | J1 | 0.043645 | 0.567992 | 0.580169 | 9521 | True |
| LLN | 97 | J0 | 0.097502 | 0.527688 | 0.507234 | 199 | False |
| LLN | 97 | J1 | 0.116249 | 0.524716 | 0.503765 | 199 | False |

J0 is primary. J1 cannot replace a failed J0 post hoc. Passing observed-exposure calibration alone does not establish simulator transfer.

## LIST quality

| kind | dataset | protocol | model | recall | ndcg |
| --- | --- | --- | --- | --- | --- |
| grpo | KuaiRec | GTS | GRPO-R6 | 0.027287 | 0.404524 |
| grpo | KuaiRec | GTS | GRPO-R7 | 0.027332 | 0.405678 |
| grpo | KuaiRec | GTS | REINFORCE-R6 | 0.026777 | 0.396881 |
| grpo | KuaiRec | GTS | SFT | 0.026605 | 0.395245 |
| grpo | KuaiRec | GTS | SFT-extra | 0.023274 | 0.347864 |
| grpo | KuaiRec | GTS | Static-cos | 0.006255 | 0.081149 |
| grpo | KuaiRec | GTS | Static-dot | 0.014000 | 0.230735 |
| grpo | ML-1M | GTS | GRPO-R6 | 0.041889 | 0.094320 |
| grpo | ML-1M | GTS | GRPO-R7 | 0.041736 | 0.094671 |
| grpo | ML-1M | GTS | REINFORCE-R6 | 0.034220 | 0.084514 |
| grpo | ML-1M | GTS | SFT | 0.033311 | 0.082377 |
| grpo | ML-1M | GTS | SFT-extra | 0.021320 | 0.060138 |
| grpo | ML-1M | GTS | Static-cos | 0.034359 | 0.068308 |
| grpo | ML-1M | GTS | Static-dot | 0.057225 | 0.117508 |
| planning | KuaiRec | GTS | C0.PlanK-study | 0.004199 | 0.057412 |
| planning | KuaiRec | GTS | C0.plan1_cos | 0.004199 | 0.059309 |
| planning | KuaiRec | GTS | C0.static_cos | 0.004199 | 0.059272 |
| planning | KuaiRec | GTS | C1.PlanK-study | 0.006510 | 0.084982 |
| planning | KuaiRec | GTS | C1.plan1_cos | 0.006611 | 0.086053 |
| planning | KuaiRec | GTS | C1.static_cos | 0.006588 | 0.085813 |
| planning | KuaiRec | GTS | C2.PlanK-study | 0.005961 | 0.080139 |
| planning | KuaiRec | GTS | C2.plan1_cos | 0.006044 | 0.081120 |
| planning | KuaiRec | GTS | C2.static_cos | 0.006116 | 0.081535 |
| planning | KuaiRec | GTS | C3-bin.PlanK-study | 0.005569 | 0.074533 |
| planning | KuaiRec | GTS | C3-bin.plan1_cos | 0.005635 | 0.073871 |
| planning | KuaiRec | GTS | C3-bin.static_cos | 0.005684 | 0.074452 |
| planning | KuaiRec | GTS | C3.PlanK-study | 0.005569 | 0.074533 |
| planning | KuaiRec | GTS | C3.plan1_cos | 0.005635 | 0.073871 |
| planning | KuaiRec | GTS | C3.static_cos | 0.005684 | 0.074452 |
| planning | KuaiRec | GTS | C4.PlanK-study | 0.005681 | 0.075128 |
| planning | KuaiRec | GTS | C4.plan1_cos | 0.005661 | 0.074748 |
| planning | KuaiRec | GTS | C4.static_cos | 0.005661 | 0.074748 |
| planning | KuaiRec | GTS | binary | 0.019823 | 0.294533 |
| planning | KuaiRec | GTS | no_update | 0.019780 | 0.293992 |
| planning | KuaiRec | GTS | optimistic | 0.019798 | 0.294232 |
| planning | KuaiRec | LLN | C0.PlanK-study | 0.002344 | 0.001479 |
| planning | KuaiRec | LLN | C0.plan1_cos | 0.002344 | 0.001479 |
| planning | KuaiRec | LLN | C0.static_cos | 0.002344 | 0.001479 |
| planning | KuaiRec | LLN | C1.PlanK-study | 0.001563 | 0.000984 |
| planning | KuaiRec | LLN | C1.plan1_cos | 0.001563 | 0.000954 |
| planning | KuaiRec | LLN | C1.static_cos | 0.001563 | 0.000954 |
| planning | KuaiRec | LLN | C2.PlanK-study | 0.002344 | 0.001383 |
| planning | KuaiRec | LLN | C2.plan1_cos | 0.002344 | 0.001329 |
| planning | KuaiRec | LLN | C2.static_cos | 0.002344 | 0.001329 |
| planning | KuaiRec | LLN | C3-bin.PlanK-study | 0.002344 | 0.001277 |
| planning | KuaiRec | LLN | C3-bin.plan1_cos | 0.002344 | 0.001301 |
| planning | KuaiRec | LLN | C3-bin.static_cos | 0.002344 | 0.001277 |
| planning | KuaiRec | LLN | C3.PlanK-study | 0.002344 | 0.001277 |
| planning | KuaiRec | LLN | C3.plan1_cos | 0.002344 | 0.001301 |
| planning | KuaiRec | LLN | C3.static_cos | 0.002344 | 0.001277 |
| planning | KuaiRec | LLN | C4.PlanK-study | 0.002344 | 0.001301 |
| planning | KuaiRec | LLN | C4.plan1_cos | 0.002344 | 0.001301 |
| planning | KuaiRec | LLN | C4.static_cos | 0.002344 | 0.001301 |
| planning | KuaiRec | LLN | binary | 0.007292 | 0.005645 |
| planning | KuaiRec | LLN | no_update | 0.007552 | 0.005809 |
| planning | KuaiRec | LLN | optimistic | 0.007292 | 0.005645 |

## Paired contrasts

| kind | dataset | protocol | method | control | metric | delta | ci_low | ci_high | users | seeds |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| world | KuaiRec | GTS | X1 | X0 | logloss | 0.004733 | 0.002547 | 0.006971 | 256 | 3 |
| world | KuaiRec | GTS | X2-fresh | X1-fresh | logloss | -0.002629 | -0.004574 | -0.000696 | 256 | 3 |
| world | KuaiRec | GTS | B-GRU | X1 | logloss | -0.018502 | -0.023158 | -0.014020 | 256 | 3 |
| world | KuaiRec | GTS | B-GRU | Set20 | logloss | -0.004059 | -0.006707 | -0.001384 | 256 | 3 |
| world | KuaiRec | GTS | B-GRU | B-shuffle | logloss | -0.002928 | -0.004732 | -0.001186 | 256 | 3 |
| world | KuaiRec | GTS | A-analytic.step3 | C-neural.step3 | logloss | -0.084413 | -0.139356 | -0.031875 | 125 | 3 |
| world | KuaiRec | LLN | X1 | X0 | logloss | 0.002583 | -0.013561 | 0.018244 | 91 | 3 |
| world | KuaiRec | LLN | X2-fresh | X1-fresh | logloss | 0.002115 | -0.010646 | 0.014889 | 91 | 3 |
| world | KuaiRec | LLN | B-GRU | X1 | logloss | -0.015067 | -0.048034 | 0.021467 | 91 | 3 |
| world | KuaiRec | LLN | B-GRU | Set20 | logloss | 0.002703 | -0.019742 | 0.026715 | 91 | 3 |
| world | KuaiRec | LLN | B-GRU | B-shuffle | logloss | 0.003044 | -0.010023 | 0.016524 | 91 | 3 |
| world | KuaiRec | LLN | A-analytic.step3 | C-neural.step3 | logloss | -0.127241 | not estimable | not estimable | 1 | 3 |
| grpo | KuaiRec | GTS | GRPO-R6 | SFT | recall | 0.000682 | 0.000456 | 0.000907 | 1000 | 3 |
| grpo | KuaiRec | GTS | GRPO-R6 | SFT | ndcg | 0.009279 | 0.006504 | 0.012035 | 1000 | 3 |
| grpo | KuaiRec | GTS | GRPO-R6 | SFT-extra | recall | 0.004013 | 0.003395 | 0.004624 | 1000 | 3 |
| grpo | KuaiRec | GTS | GRPO-R6 | SFT-extra | ndcg | 0.056660 | 0.047343 | 0.065962 | 1000 | 3 |
| grpo | KuaiRec | GTS | GRPO-R6 | REINFORCE-R6 | recall | 0.000510 | 0.000309 | 0.000702 | 1000 | 3 |
| grpo | KuaiRec | GTS | GRPO-R6 | REINFORCE-R6 | ndcg | 0.007643 | 0.005405 | 0.009831 | 1000 | 3 |
| grpo | KuaiRec | GTS | GRPO-R6 | Static-dot | recall | 0.013287 | 0.012402 | 0.014158 | 1000 | 3 |
| grpo | KuaiRec | GTS | GRPO-R6 | Static-dot | ndcg | 0.173789 | 0.160709 | 0.186883 | 1000 | 3 |
| grpo | KuaiRec | GTS | GRPO-R6 | Static-cos | recall | 0.021032 | 0.020175 | 0.021880 | 1000 | 3 |
| grpo | KuaiRec | GTS | GRPO-R6 | Static-cos | ndcg | 0.323375 | 0.309872 | 0.337183 | 1000 | 3 |
| grpo | ML-1M | GTS | GRPO-R6 | SFT | recall | 0.008578 | 0.004579 | 0.012957 | 481 | 3 |
| grpo | ML-1M | GTS | GRPO-R6 | SFT | ndcg | 0.011943 | 0.007693 | 0.016336 | 481 | 3 |
| grpo | ML-1M | GTS | GRPO-R6 | SFT-extra | recall | 0.020569 | 0.013492 | 0.028363 | 481 | 3 |
| grpo | ML-1M | GTS | GRPO-R6 | SFT-extra | ndcg | 0.034181 | 0.025446 | 0.043176 | 481 | 3 |
| grpo | ML-1M | GTS | GRPO-R6 | REINFORCE-R6 | recall | 0.007669 | 0.004048 | 0.011763 | 481 | 3 |
| grpo | ML-1M | GTS | GRPO-R6 | REINFORCE-R6 | ndcg | 0.009805 | 0.006210 | 0.013534 | 481 | 3 |
| grpo | ML-1M | GTS | GRPO-R6 | Static-dot | recall | -0.015336 | -0.024744 | -0.006309 | 481 | 3 |
| grpo | ML-1M | GTS | GRPO-R6 | Static-dot | ndcg | -0.023189 | -0.033567 | -0.013006 | 481 | 3 |
| grpo | ML-1M | GTS | GRPO-R6 | Static-cos | recall | 0.007530 | -0.004194 | 0.018891 | 481 | 3 |
| grpo | ML-1M | GTS | GRPO-R6 | Static-cos | ndcg | 0.026012 | 0.013695 | 0.038736 | 481 | 3 |
| planning | KuaiRec | GTS | binary | optimistic | recall | 0.000025 | -0.000068 | 0.000124 | 256 | 3 |
| planning | KuaiRec | GTS | binary | optimistic | ndcg | 0.000301 | -0.000400 | 0.001009 | 256 | 3 |
| planning | KuaiRec | GTS | C3.PlanK-study | C3.plan1_cos | recall | -0.000066 | -0.000267 | 0.000083 | 256 | 3 |
| planning | KuaiRec | GTS | C3.PlanK-study | C3.plan1_cos | ndcg | 0.000663 | -0.000963 | 0.002442 | 256 | 3 |
| planning | KuaiRec | LLN | binary | optimistic | recall | 0.000000 | 0.000000 | 0.000000 | 256 | 3 |
| planning | KuaiRec | LLN | binary | optimistic | ndcg | 0.000000 | 0.000000 | 0.000000 | 256 | 3 |
| planning | KuaiRec | LLN | C3.PlanK-study | C3.plan1_cos | recall | 0.000000 | 0.000000 | 0.000000 | 256 | 3 |
| planning | KuaiRec | LLN | C3.PlanK-study | C3.plan1_cos | ndcg | -0.000024 | -0.000071 | 0.000000 | 256 | 3 |

A user-bootstrap interval is not estimable with one independent user. In particular, the LLN third-step comparison has two windows from one user and cannot support an inferential conclusion. Intervals also condition on the fixed item factors and the three fitted seeds.

## Verified inventory

| run | kind | dataset | protocol | seed | seconds |
| --- | --- | --- | --- | --- | --- |
| world_KuaiRec_GTS_17 | world | KuaiRec | GTS | 17 | 141.689859 |
| grpo_ML-1M_GTS_17 | grpo | ML-1M | GTS | 17 | 67.186005 |
| planning_KuaiRec_GTS_17 | planning | KuaiRec | GTS | 17 | 639.547574 |
| world_KuaiRec_LLN_17 | world | KuaiRec | LLN | 17 | 243.740755 |
| grpo_KuaiRec_GTS_17 | grpo | KuaiRec | GTS | 17 | 56.062115 |
| planning_KuaiRec_LLN_17 | planning | KuaiRec | LLN | 17 | 764.702161 |
| world_KuaiRec_GTS_41 | world | KuaiRec | GTS | 41 | 145.155160 |
| grpo_ML-1M_GTS_41 | grpo | ML-1M | GTS | 41 | 67.215803 |
| planning_KuaiRec_GTS_41 | planning | KuaiRec | GTS | 41 | 629.878704 |
| world_KuaiRec_LLN_41 | world | KuaiRec | LLN | 41 | 240.677955 |
| grpo_KuaiRec_GTS_41 | grpo | KuaiRec | GTS | 41 | 56.109381 |
| planning_KuaiRec_LLN_41 | planning | KuaiRec | LLN | 41 | 753.957251 |
| world_KuaiRec_GTS_97 | world | KuaiRec | GTS | 97 | 144.383002 |
| grpo_ML-1M_GTS_97 | grpo | ML-1M | GTS | 97 | 68.538673 |
| planning_KuaiRec_GTS_97 | planning | KuaiRec | GTS | 97 | 661.352319 |
| world_KuaiRec_LLN_97 | world | KuaiRec | LLN | 97 | 235.785247 |
| grpo_KuaiRec_GTS_97 | grpo | KuaiRec | GTS | 97 | 55.998685 |
| planning_KuaiRec_LLN_97 | planning | KuaiRec | LLN | 97 | 767.420830 |
