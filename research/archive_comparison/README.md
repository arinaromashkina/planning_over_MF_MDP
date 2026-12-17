# Executed archive / article-formula comparison

Start with [the Russian findings](findings_ru.md), then the
[complete tables](tables_ru.md). [PROTOCOL.md](PROTOCOL.md) records the chosen
experimental conditions, including all choices not reported by the article.
The target is arXiv:2607.02115v2; the archive's thesis and saved tables are
separate controls.

## Reproduce the runs

Run from the repository root on the compute server. The original source and
data from `PlanMCTSALS 9.zip` must be available as `vendor_archive/`; the import
guard checks every original Python source against `archive_source_hashes.json`.
Datasets must be present at the paths in `sources_server.json`. That file is a
server path registry, not a downloader. No source patches to the archive are
needed. Use Python 3.11.18 and the pinned comparison requirements.

```bash
python3.11 -m venv .venv
.venv/bin/python -m pip install -r experiments/archive_comparison/requirements.txt
export PYTHONPATH=src
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
.venv/bin/python -m pytest -q experiments/archive_comparison/test_comparison.py
.venv/bin/python experiments/archive_comparison/prepare.py \
  --source-config research/archive_comparison/sources_server.json \
  --output data/common_v1
.venv/bin/python experiments/archive_comparison/launch.py \
  --mode native --archive vendor_archive --workers 4 \
  --output outputs/native_20261216
.venv/bin/python experiments/archive_comparison/launch.py \
  --mode matched --archive vendor_archive --prepared data/common_v1 --workers 4 \
  --output outputs/matched_20261216
.venv/bin/python experiments/archive_comparison/summarize.py \
  --results outputs --output research/archive_comparison
```

The launchers refuse to overwrite existing runs. Use new output directories
for a new series and retain the original series for auditing. To summarize a
different series, place its native and matched directories under the expected
names in a new results root. The scripts do not select settings by distance
to published test metrics.

Native ML-1M expects `vendor_archive/data/movielens/ml-1m.zip` containing
`ml-1m/ratings.dat`. In the executed series that ZIP was created from the
existing official ratings file; no synthetic ratings were introduced.

## Audit the result

- `aggregate.csv`: native and matched means and sample SD; separate tracks.
- `per_seed.csv`: every evaluated method and factor seed.
- `paired_differences.csv`: same-user differences, averaged across seeds before
  a 10,000-draw user bootstrap. Exploratory intervals, conditional on these
  users, data slices and three models; no multiple-testing correction.
- `coverage.csv`: evaluated/eligible users, target coverage, already-seen
  positives and maximum attainable Recall@10 under the action restrictions.
- `tree_diagnostics.csv`: actual searched path, greedy completion and exact
  ranking equality with the cosine baseline for each seed.
- `selected_parameters.csv`: settings selected on validation only.
- `published_gaps.csv`: numerical gaps to the article, **not** a claim of equal
  experimental conditions.
- `archive_saved_comparison.csv`: seed0 versus the archive's rounded saved
  outputs. Their source hashes are in `saved_results_provenance.json`.
- `dataset_metadata.json`: split sizes, source hashes and filtering rules.
- `artifact_verification.csv`, `summary_verification.json`: completed jobs,
  independently recomputed ranking rows and hashes checked after transfer.

Full evidence remains at `/root/work/mf-mdp-archive-v-paper/outputs/` on the
server: raw recommendations, targets, factors, configurations, selections,
manifests, progress and process exit records. Small evidence files were also
downloaded to the ignored local `outputs/archive_comparison/server/` tree.
Factors and datasets stay on the server and are excluded from Git.

The local aggregator checks every downloaded manifest artifact, independently
recomputes Recall/nDCG, verifies the same users and targets between methods,
and checks fixed roots across seeds. The server verifier additionally checks
the factors' SHA256. A successful process start is not treated as a result.

## Preparation and environment provenance

The ML-1M inputs were prepared before adding the missing-timestamp exclusion
needed by KuaiRec. Their recorded preparer SHA is
`aab018b53772ec532257c9cd95f530881998c42ebdab18fbeb1688ff11027440`.
The remaining inputs use
`d4a73b4979ab174680104c9e0e1aba035aeeaa4f23ed78b6d5a2b10083b11d7b`.
The earlier script is retained in the ignored
`outputs/archive_comparison/source_history/prepare_before_missing_time_fix.py`.
The change has no effect on ML-1M, whose user/item/time fields are complete.
Prepared inputs were not overwritten while jobs were running.

Some early configurations list helper-source hashes from before that change.
Those preparation helpers are not called by native runs. The source guard
checks the original archive for every run. Compare historical source hashes
against the recorded source snapshot, not blindly against today's directory.

The separate `environment_probe_ml100k_np126` uses NumPy 1.26.4 installed under
`deps_np126/` via `PYTHONPATH`, leaving the main environment unchanged. Its
rankings and `tie_audit.json` show that changing NumPy changes 8/150 heldout
target sets; every changed set exchanges events sharing one timestamp. The
archive uses an unstable timestamp sort. Neither tested NumPy version fully
recovers the saved ML-100k notebook table.

## Continuation on official data

See [official-source findings](../official_data/findings_ru.md) and
[commands](../official_data/README.md). That series replaces the small VK
approximations and retains this earlier series unchanged as a reference.
