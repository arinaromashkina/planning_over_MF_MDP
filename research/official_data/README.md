# Official-data continuation of the article reproduction

Results and interpretation: [findings_ru.md](findings_ru.md).
Complete numbers: [tables_ru.md](tables_ru.md).
Choices registered before their evaluation: [PROTOCOL.md](PROTOCOL.md).

This continues the executed [archive comparison](../archive_comparison/README.md).
The article target is unchanged: arXiv:2607.02115v2. Official source versions
replace our small VK approximations. KuaiRec matrix/label choices, YAMBDA repeat
policy/time boundaries and validation-selected ML-1M factors are separate
conditions; they must not be silently merged into a supposed author setup.

## Server and dependencies

Executed in `/root/work/mf-mdp-official-data`, using the comparison environment
from `/root/work/mf-mdp-archive-v-paper/.venv` and the supplied archive at that
project's `vendor_archive/`. Package pins are in
`experiments/archive_comparison/requirements.txt`. Keep one BLAS/FAISS thread
per process. The previous project's input splits and saved factors are read
without modification; several runners intentionally reference those paths.

The large source files, prepared arrays, factors and user-level predictions
remain outside Git. Only aggregate evidence, source hashes and code are tracked.

## Reproduce the source series

From the server project root, in a fresh output directory layout:

```bash
export PYTHONPATH=src
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
.venv/bin/python -m pytest -q experiments/official_data/test_data.py
.venv/bin/python experiments/official_data/acquire.py \
  --manifest research/official_data/download_manifest.json \
  --output data/VK-LSVD \
  --existing /root/work/mf-mdp-study-v1/data/public/VK-LSVD
mkdir -p outputs
cp research/official_data/kuai_release_manifest.json outputs/kuai_upstream_record.json
.venv/bin/python experiments/official_data/verify_kuai_release.py
.venv/bin/python experiments/official_data/prepare_official.py \
  --vk-root data/VK-LSVD \
  --kuai-root /root/work/mf-mdp-h6/data/KuaiRec/data \
  --output data/prepared
.venv/bin/python experiments/official_data/launch.py \
  --prepared data/prepared --output outputs/main_20261216 --workers 3
```

The source downloader checks all 55 upstream LFS SHA256 values. The KuaiRec
checker verifies the pinned official Zenodo ZIP checksum and compares each
existing matrix with its uncompressed official member by SHA256. Preparation
checks full source row counts, preserves weekly row order before filtering,
keeps milliseconds, records attrition and saves original ID mappings.

The source grid is six conditions x two protocols x three seeds = 36 jobs.
Every job executes the unchanged matched runner and all ten methods. Launchers
and preparers refuse to overwrite existing output directories.

## Additional protocol and MF diagnostics

```bash
.venv/bin/python experiments/official_data/launch_repeats.py
mkdir -p outputs/yambda_official_code
curl -fL 'https://huggingface.co/datasets/yandex/yambda/raw/4dcfdd370180347ac75f6ece07d76cac196e3da4/benchmarks/yambda/constants.py' \
  -o outputs/yambda_official_code/constants.py
.venv/bin/python experiments/official_data/yambda_daily.py
.venv/bin/python experiments/official_data/tune_ml.py
```

- Repeat policy: six evaluations reusing the previous YAMBDA factors and exact
  cohorts. History continues to define the profile; only action exclusion is
  changed. Duplicate recommendations within a list remain forbidden.
  This deliberately differs from article section2.1, which restricts actions
  to unconsumed items. Numerical agreement under allow-repeat is not article
  reproduction, even though repeats are allowed by the separate YAM benchmark.
- Daily GTS: three new factor fits, each followed by exclude/allow-repeat
  evaluations. Both half-hour gaps are preserved; the article's80% threshold
  and our fixed-before-validation factors are retained. The official dataset
  benchmark's50% threshold, binary training pairs and final refit are **not**
  implicitly adopted.
- ML-1M: 16 validation-only fits, eight fixed parameter choices per protocol,
  then six evaluations of the validation winner. Selection uses ordinary
  Static-dot nDCG on up to1000 validation users. The test cohort remains the
  previous150 users. `evaluate_profile.py` is derived from the prior matched
  runner; default-profile parity checks matched all validation/test rankings
  and metrics against the saved smoke run.

## Rebuild and audit the tables

On the server, or locally after downloading JSON/JSONL evidence:

```bash
.venv/bin/python experiments/official_data/summarize_official.py \
  --new outputs \
  --previous /root/work/mf-mdp-archive-v-paper/outputs \
  --output research/official_data
```

Locally use `--new outputs/official_data/server --previous
outputs/archive_comparison/server`. Factors can remain on the server: its
verifier checks them; local verification checks transferred manifest artifacts
and independently recomputes all retrieval metrics. The aggregator refuses a
missing registered condition, failed job, changed target cohort or incorrect
validation winner. `--allow-partial` creates an explicitly incomplete diagnostic.

CSV files retain all conditions and methods, sample SD over three seeds, paired
user differences, validation choices, coverage and tree lengths. User bootstrap
averages over seeds first. Cross-dataset differences are not reported as paired
effects; changing source data also changes eligible users and catalog mappings.

After downloading the JSON evidence and the inspected public-source snapshots,
check that recorded runtime source hashes match this checkout:

```bash
rsync -az --include='*/' --include='*.json' --exclude='*' \
  root@176.53.248.106:/root/work/mf-mdp-official-data/data/prepared/ \
  outputs/official_data/prepared_manifests/
rsync -az --include='*/' --include='*.json' --exclude='*' \
  root@176.53.248.106:/root/work/mf-mdp-archive-v-paper/data/common_v1/ \
  outputs/official_data/previous_prepared_manifests/
.venv/bin/python experiments/official_data/audit_sources.py \
  --evidence outputs/official_data/server --output research/official_data
```

The audit also checks the previous preparer preserved in
`outputs/archive_comparison/source_history/prepare_before_missing_time_fix.py`
when referenced by reused old datasets. The later added daily-boundary test is
explicitly recorded as a non-runtime change to the launch-time helper inventory.
`source_snapshot.json` pins current helpers and model code. The external source
snapshots themselves remain under ignored `outputs/official_data/source_audit/`;
their hashes and upstream revisions are recorded in `public_source_snapshots.json`.

Raw evidence is in server `outputs/main_20261216`, `repeats_20261216`,
`yambda_daily_20261216`, `ml_validation_grid_20261216`, and
`ml_selected_20261216`. Earlier results remain in the previous project.
