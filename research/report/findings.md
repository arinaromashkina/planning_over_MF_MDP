# MF-MDP study v1: interim validation report

This report contains validation experiments, not confirmatory test conclusions. No T evaluation was run.

## Main findings

1. On GTS validation, C1 minus C0 changes Static-cos Recall by +0.027531 [0.016213, 0.038788] on ML-1M (481 users) and +0.002401 [0.002060, 0.002746] on KuaiRec (1000 users), averaged over 3 seeds. These estimates isolate the catalog background at fixed factors. See the separate C2/C1 and C4/C3 contrasts for the extra weight and intensity effects.

2. GRPO-Recall minus SFT is +0.008081 [-0.001775, 0.025347], and minus REINFORCE is -0.000518 [-0.003120, 0.001768]. On the same 128 users, GRPO minus Static-dot is -0.028115 [-0.056043, -0.001926]. The short training pilot does not establish an advantage over these controls.

3. Binary minus optimistic Recall is -0.000234 [-0.000708, 0.000219] on 64 KuaiRec/GTS validation users. This pilot does not establish improved LIST quality. The first chosen action matches exactly, as required.

4. User-macro response LogLoss is 0.617037 for X1, 0.613602 for GRU and 0.612385 for Set20. Predictive accuracy alone does not establish a benefit from event order. The parameter counts are not fully matched.

5. Further simulator claims are blocked by J0 calibration (ECE 0.0884 >0.05). The approximate VK_IP GTS cohort has only two users, and the neural third-step pilot only 19 windows; neither supports a broad conclusion.

All intervals above are nominal, descriptive validation intervals. No family-corrected confirmatory claim is made.

## Completed evidence

- 30 verified confidence runs across five dataset labels and both protocols. Each fixed-factor run evaluates C0–C4 plus C3-bin; 30 ranking configurations share their eligible users.

- 10,500 regular-condition pair replacements agree with independent dense solves (maximum absolute error below 7e-15). Ill-conditioned drift is separately reported.

- Response, GRU/Set20, neural dynamics, GRPO and outcome/MCTS pilots have separate artifact verification. A positive point estimate is not a confirmed hypothesis.

## Fixed-factor confidence

![Confidence comparison](figures/confidence.png)

| dataset | protocol | method_id | recall_mean | ndcg_mean |
| --- | --- | --- | --- | --- |
| KuaiRec | GTS | C0.static_cos.common_root | 0.004795 | 0.066563 |
| KuaiRec | GTS | C1.static_cos.common_root | 0.007196 | 0.092645 |
| KuaiRec | GTS | C2.static_cos.common_root | 0.006719 | 0.086305 |
| KuaiRec | GTS | C3-bin.static_cos.common_root | 0.006106 | 0.078997 |
| KuaiRec | GTS | C3.static_cos.common_root | 0.006106 | 0.078997 |
| KuaiRec | GTS | C4.static_cos.common_root | 0.006136 | 0.079175 |
| KuaiRec | LLN | C0.static_cos.common_root | 0.000533 | 0.000361 |
| KuaiRec | LLN | C1.static_cos.common_root | 0.002133 | 0.001307 |
| KuaiRec | LLN | C2.static_cos.common_root | 0.001933 | 0.001185 |
| KuaiRec | LLN | C3-bin.static_cos.common_root | 0.001600 | 0.000989 |
| KuaiRec | LLN | C3.static_cos.common_root | 0.001600 | 0.000989 |
| KuaiRec | LLN | C4.static_cos.common_root | 0.001600 | 0.000989 |
| ML-1M | GTS | C0.static_cos.common_root | 0.020671 | 0.034047 |
| ML-1M | GTS | C1.static_cos.common_root | 0.048202 | 0.089703 |
| ML-1M | GTS | C2.static_cos.common_root | 0.043765 | 0.083802 |
| ML-1M | GTS | C3-bin.static_cos.common_root | 0.035129 | 0.070320 |
| ML-1M | GTS | C3.static_cos.common_root | 0.035129 | 0.070320 |
| ML-1M | GTS | C4.static_cos.common_root | 0.035543 | 0.070732 |
| ML-1M | LLN | C0.static_cos.common_root | 0.035924 | 0.027561 |
| ML-1M | LLN | C1.static_cos.common_root | 0.067498 | 0.056998 |
| ML-1M | LLN | C2.static_cos.common_root | 0.068172 | 0.057053 |
| ML-1M | LLN | C3-bin.static_cos.common_root | 0.064247 | 0.053335 |
| ML-1M | LLN | C3.static_cos.common_root | 0.064247 | 0.053335 |
| ML-1M | LLN | C4.static_cos.common_root | 0.064769 | 0.053562 |
| VK_IP | GTS | C0.static_cos.common_root | 0.333333 | 0.333333 |
| VK_IP | GTS | C1.static_cos.common_root | 0.500000 | 0.331189 |
| VK_IP | GTS | C2.static_cos.common_root | 0.500000 | 0.331189 |
| VK_IP | GTS | C3-bin.static_cos.common_root | 0.500000 | 0.327377 |
| VK_IP | GTS | C3.static_cos.common_root | 0.500000 | 0.327377 |
| VK_IP | GTS | C4.static_cos.common_root | 0.500000 | 0.327377 |
| VK_IP | LLN | C0.static_cos.common_root | 0.354133 | 0.303675 |
| VK_IP | LLN | C1.static_cos.common_root | 0.327533 | 0.279784 |
| VK_IP | LLN | C2.static_cos.common_root | 0.337400 | 0.289532 |
| VK_IP | LLN | C3-bin.static_cos.common_root | 0.348533 | 0.300058 |
| VK_IP | LLN | C3.static_cos.common_root | 0.348533 | 0.300058 |
| VK_IP | LLN | C4.static_cos.common_root | 0.348800 | 0.300374 |
| VK_UP | GTS | C0.static_cos.common_root | 0.001481 | 0.001482 |
| VK_UP | GTS | C1.static_cos.common_root | 0.002358 | 0.001952 |
| VK_UP | GTS | C2.static_cos.common_root | 0.002358 | 0.001957 |
| VK_UP | GTS | C3-bin.static_cos.common_root | 0.002358 | 0.002161 |
| VK_UP | GTS | C3.static_cos.common_root | 0.002358 | 0.002161 |
| VK_UP | GTS | C4.static_cos.common_root | 0.002358 | 0.002136 |
| VK_UP | LLN | C0.static_cos.common_root | 0.001333 | 0.000778 |
| VK_UP | LLN | C1.static_cos.common_root | 0.002000 | 0.001140 |
| VK_UP | LLN | C2.static_cos.common_root | 0.002000 | 0.001232 |
| VK_UP | LLN | C3-bin.static_cos.common_root | 0.001333 | 0.000892 |
| VK_UP | LLN | C3.static_cos.common_root | 0.001333 | 0.000892 |
| VK_UP | LLN | C4.static_cos.common_root | 0.001333 | 0.000892 |
| YAMBDA | GTS | C0.static_cos.common_root | 0.000533 | 0.012245 |
| YAMBDA | GTS | C1.static_cos.common_root | 0.002355 | 0.020661 |
| YAMBDA | GTS | C2.static_cos.common_root | 0.002182 | 0.020933 |
| YAMBDA | GTS | C3-bin.static_cos.common_root | 0.002267 | 0.023290 |
| YAMBDA | GTS | C3.static_cos.common_root | 0.002719 | 0.023468 |
| YAMBDA | GTS | C4.static_cos.common_root | 0.002719 | 0.023503 |
| YAMBDA | LLN | C0.static_cos.common_root | 0.000000 | 0.000000 |
| YAMBDA | LLN | C1.static_cos.common_root | 0.005208 | 0.002575 |
| YAMBDA | LLN | C2.static_cos.common_root | 0.001736 | 0.000904 |
| YAMBDA | LLN | C3-bin.static_cos.common_root | 0.000000 | 0.000000 |
| YAMBDA | LLN | C3.static_cos.common_root | 0.000000 | 0.000000 |
| YAMBDA | LLN | C4.static_cos.common_root | 0.000000 | 0.000000 |

All targets, including cold or unretrieved items, remain in Recall denominators. C3 cosine top-100 is the common pool; full-catalog C3 dot/cosine controls are in the CSV tables. C3-bin controls repeated positives. H02b repeat cohorts currently refer to known-factor positive histories.

Paired user bootstrap intervals (10,000 resamples) are in `tables/confidence_contrasts.csv`. Seeds are averaged within user before resampling. These are nominal descriptive intervals; no Holm-confirmatory claims are made on validation.

## Data scope

ML-1M uses ratings >=4 and rating/5 strength. KuaiRec uses the small matrix and watch_ratio >=.8; strength is clipped at 1. YAMBDA is a deterministic 1% hash of users from official 50M listens (86 users before eligibility). VK uses explicitly approximate early-training top-1% filters inside the official up0.001_ip0.001 source slice. Official week25/week26 are respected for VK GTS.

The approximate VK_IP GTS validation cohort has only 2 eligible users. Its effect estimates cannot support a population conclusion. Selection on early popular items causes severe temporal attrition. VK_UP and VK_IP are dependent slices, not independent replications.

## Response and dynamics

| model | user_macro_logloss | users |
| --- | --- | --- |
| A-analytic.step3 | 0.653586 | 11 |
| B-GRU | 0.613602 | 32 |
| C-neural.step3 | 0.692807 | 11 |
| C-static.step3 | 0.644888 | 11 |
| J0 | 0.635377 | 32 |
| Set20 | 0.612385 | 32 |
| X0 | 0.620077 | 32 |
| X1 | 0.617037 | 32 |
| X1-fresh | 0.628177 | 32 |
| X2-fresh | 0.636437 | 32 |

J0 fails the ECE<=0.05 gate (0.0884). Thus H11 simulator-transfer experiments remain blocked. The third-step comparison has only 19 windows; it is an implementation pilot, not a noninferiority result. GRU and Set20 differ in parameter counts. Early stopping and temperature calibration share the internal holdout in this pilot.

## Offline GRPO

![GRPO paired pilot effects](figures/grpo_pilot.png)

| method_id | recall | ndcg |
| --- | --- | --- |
| GRPO-R6 | 0.030122 | 0.075084 |
| GRPO-R7 | 0.031061 | 0.076306 |
| REINFORCE-R6 | 0.030640 | 0.074878 |
| SFT | 0.022041 | 0.068063 |
| SFT-extra | 0.013290 | 0.053884 |

GRPO starts from the same SFT weights as REINFORCE. There are 20 collections, 8 lists per root, final Recall/nDCG reward, frozen reference, exact masked KL and stored supports. SFT-extra matches extra optimizer steps, not elapsed time. Quality is measured on 128 common validation users. `tables/grpo_contrasts.csv` also compares with Static on these exact users.

## Outcomes and planning

| method_id | recall | ndcg |
| --- | --- | --- |
| C0.PlanK-study | 0.006967 | 0.111467 |
| C0.plan1_cos | 0.006967 | 0.114286 |
| C0.static_cos | 0.006967 | 0.114386 |
| C1.PlanK-study | 0.009089 | 0.140321 |
| C1.plan1_cos | 0.009058 | 0.139191 |
| C1.static_cos | 0.009058 | 0.139382 |
| C2.PlanK-study | 0.008673 | 0.136173 |
| C2.plan1_cos | 0.008566 | 0.133024 |
| C2.static_cos | 0.008566 | 0.132963 |
| C3-bin.PlanK-study | 0.008317 | 0.125826 |
| C3-bin.plan1_cos | 0.008251 | 0.126157 |
| C3-bin.static_cos | 0.008251 | 0.125828 |
| C3.PlanK-study | 0.008317 | 0.125826 |
| C3.plan1_cos | 0.008251 | 0.126157 |
| C3.static_cos | 0.008251 | 0.125828 |
| C4.PlanK-study | 0.008228 | 0.127311 |
| C4.plan1_cos | 0.008161 | 0.125538 |
| C4.static_cos | 0.008161 | 0.125538 |
| binary | 0.024030 | 0.391824 |
| no_update | 0.023781 | 0.388285 |
| optimistic | 0.024264 | 0.393763 |

The first action is invariant between optimistic, binary and no-update laws. All particles share one selected list prefix. PlanK-study uses optimistic C3 transitions, depth3, 128 paths, width20, zero terminal value and root_topK. It is not the legacy paper trajectory readout. Timing here excludes initial-state/retrieval work and cannot establish H12.

## Remaining work

The 230-cell registry retains all missing conditions. Not yet complete: full test freeze/evaluation; confidence tuning and shuffled-strength controls; response-model replication and parameter-matched order controls; three-class VK response and H05; calibrated independent judge and GRPO-SIM; stochastic depth interaction H09; full-request paired latency H12; float32 and cache performance K03.

Next compute should first address the weakly calibrated judge, small H07 cohort and VK_IP temporal attrition. Expanding training or choosing models using these validation results requires a newly recorded configuration before test access. Preserve negative and inconclusive results.

## Reproduction

See `reproduce.md`, `tables/run_inventory.csv`, and each git-ignored run's manifest/verification files. All original paper/reproduction artifacts remain intact. The status-hash ordering defect in early GPU pilots was repaired with original manifests preserved; scientific artifact hashes were unchanged.
