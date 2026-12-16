# Reproduction commands

Run the numerical and contract tests locally:

```bash
PYTHONPATH=src OPENBLAS_NUM_THREADS=1 .venv/bin/python -m pytest -q
```

Torch tests additionally run in the server environment. All research compute
uses the isolated checkout `/root/work/mf-mdp-study-v1`:

```bash
cd /root/work/mf-mdp-study-v1
export PYTHONPATH="$PWD/deps:$PWD/src"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
PY=/root/work/mf-mdp-h14/.venv/bin/python
```

Every output directory below must be a **new path**. Completed runs refuse to
overwrite it. Their original commands and arguments are recorded in manifests.

```bash
"$PY" experiments/study/audit_kernel.py --out outputs/study/kernel_new
"$PY" experiments/study/run_confidence.py \
  --data /root/work/mf-mdp-h3/data/ml-1m/ratings.dat --dataset ML-1M \
  --protocol GTS --seed 17 --max-roots 1000 --out outputs/study/ML1M_GTS_new
"$PY" experiments/study/verify_confidence.py outputs/study/ML1M_GTS_new
```

Use the completed four-cell pilot plus the 26-cell batch for the recorded
three-seed results. `run_batch.py` is a finite launcher for the 26 remaining
cells, with two workers and persistent status. It does not open T.

GPU pilots:

```bash
"$PY" experiments/study/run_world.py \
  --data /root/work/mf-mdp-h6/data/KuaiRec/data/small_matrix.csv \
  --dataset KuaiRec --protocol GTS --max-users 32 \
  --factors outputs/study/pilot_20261215T210158Z/KuaiRec_GTS_17/factors.npz \
  --out outputs/study/world_new
"$PY" experiments/study/verify_world.py outputs/study/world_new

"$PY" experiments/study/run_grpo.py \
  --data /root/work/mf-mdp-h3/data/ml-1m/ratings.dat --dataset ML-1M --protocol GTS \
  --factors outputs/study/pilot_20261215T210158Z/ML-1M_GTS_17/factors.npz \
  --out outputs/study/grpo_new
"$PY" experiments/study/verify_confidence.py outputs/study/grpo_new

"$PY" experiments/study/run_planning.py \
  --data /root/work/mf-mdp-h6/data/KuaiRec/data/small_matrix.csv \
  --dataset KuaiRec --protocol GTS --max-roots 64 \
  --factors outputs/study/pilot_20261215T210158Z/KuaiRec_GTS_17/factors.npz \
  --response outputs/study/world_KuaiRec_GTS_17/X1.pt \
  --out outputs/study/planning_new
"$PY" experiments/study/verify_confidence.py outputs/study/planning_new
```

Public sources and dataset preparation:

```bash
"$PY" experiments/study/fetch_public.py --dataset all
# Once downloaded, forbid all network operations while rebuilding VK slices:
"$PY" experiments/study/fetch_public.py --dataset VK --offline
```

Pinned source revisions are in the downloader and `data/public/*manifest*.json`.
Only local anonymous IDs, event feedback, duration and order are used; no user
demographic metadata or embeddings are downloaded. The approximate VK v2
selection uses the early 60% of official training events. Do not silently use
the discarded week00-only v1 preparation.

Rebuild aggregate tables from saved verified artifacts on the server:

```bash
"$PY" experiments/study/build_report.py
```

The local report figures need only the exported CSV aggregates and matplotlib:

```bash
.venv/bin/python experiments/study/plot_report.py
```

Large factors remain on the server. Local `outputs/study/` retains metrics,
rankings, predictions, logs and manifests. Remote verification checks every
artifact including factor bytes. The original deployed source snapshot is
`outputs/study/source_snapshot_validation_v1.tar.gz`, SHA256
`b853dd9214f1bcfe2cf715d1f8cd06102f6f8d820c20f817c4ec064e1cf98dbb`.
Later numerical guards and status-finalization fixes are recorded separately.
