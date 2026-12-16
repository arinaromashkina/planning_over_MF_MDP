# Study v1 execution

Owner request: continue research using `ials_fold_in.pdf`, `mf_mdp_plan.pdf` and
the 19-file `new_experiment` specification. Public YAMBDA and approximate VK
slices were explicitly authorized. No commit, push or publication is performed.

## Compute and environments

- Server: `root@176.53.248.106`, NVIDIA L4 with 23,034 MiB; about 163 GiB disk
  free after acquisition. Separate directory `/root/work/mf-mdp-study-v1`.
- Interpreter: existing `/root/work/mf-mdp-h14/.venv/bin/python`, read-only reuse
  of Python 3.14 and torch 2.14.1+cu126. Dependencies are isolated in the new
  checkout's `deps/`; historical virtual environments were not modified.
- Local development/tests use the existing Python 3.11 `.venv`. This environment
  difference is a documented deviation from the project's Python 3.11 default.
- CPU jobs use one BLAS/OpenMP thread and at most two workers. GPU pilots use
  CUDA and save trained checkpoints. Sources stay local/on the owned server.

## Completed run identities

| Batch | Server-relative path | Evidence |
|---|---|---|
| Initial confidence, 4 cells | `outputs/study/pilot_20261215T210158Z` | ML-1M/KuaiRec × LLN/GTS, seed17 |
| Remaining confidence, 26 cells | `outputs/study/confidence_three_seeds_v1` | All five dataset labels × both protocols completed with seeds17/41/97 |
| Kernel, initial audit | `outputs/study/kernel_v1` | 10,500 regular replacements and 1,000-step stress sequences |
| Kernel, numerical guard | `outputs/study/kernel_v2` | Repeated audit after the ill-conditioning fallback; see `report/hypotheses/KERNEL.md` |
| World models | `outputs/study/world_KuaiRec_GTS_17` | Response/GRU/Set20/neural dynamics and independent J0 |
| GRPO | `outputs/study/grpo_ML-1M_GTS_17` | Five policies, 512 train roots, 128 validation roots |
| Outcomes/MCTS | `outputs/study/planning_KuaiRec_GTS_17` | Six confidence variants with trees; three outcome laws, 64 roots |

The earlier `pilot_20261215T210123Z` failed before model execution because an
experiment-script destination directory was missing. It is preserved separately.
Final-status hash metadata was corrected in the three GPU/planning pilots with
original manifests retained; model, ranking and prediction hashes were unchanged.

## Interpretation limits

This is the first **validation** series. It is not the complete P4/P5 test matrix.
All 230 inventory cells are retained. The report names each pending dependency.
No T metric was computed and no test-guided tuning occurred. Data are partitioned
using T boundaries as specified, but test targets are not passed to any model.

YAMBDA is a deterministic pilot subset of the official 50M listens release.
VK_IP/VK_UP are approximate slices within official up0.001_ip0.001; popular
items/users were selected using the first 60% of official training events.
The source release's own full-training popularity selection conditions LLN.
The resulting VK_IP GTS validation cohort has only two eligible users.

The independent J0 fails ECE<=0.05, so confirmatory simulator policy comparison
is blocked. Neural third-step prediction uses only 19 validation windows. No
H07 noninferiority, H09 depth interaction, or H12 full-request speedup is claimed.
