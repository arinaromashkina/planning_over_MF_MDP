# Data status for the article's remaining benchmark rows

Inspected on 2026-12-16. These are source availability findings, not new results.

| Benchmark | Available source | Replication limitation |
|---|---|---|
| ML-1M | `/root/work/mf-mdp-h3/data/ml-1m/ratings.dat` | Positive threshold matches article (rating >=4); exact splits and factor settings unknown |
| KuaiRec | `/root/work/mf-mdp-h6/data/KuaiRec/data/small_matrix.csv` | Article does not identify matrix or numerical watch threshold; archive uses >=2.0, study used >=0.8 |
| YAMBDA | Full official `flat/50m/listens.parquet` already on server: 46,467,212 listening events, 369,110,332 bytes | Use listens >=80%, not the archive's likes; exact article source size and user cohort unknown |
| VK_IP | Public approximate slice: 1,225,409 events, 10,000 users, 160 items | Top1% items inside official up0.001/ip0.001 sample, not the article's identified slice |
| VK_UP | Public approximate slice: 785,991 events, 100 users, 19,579 items | Top1% users inside the same sample, not the article's identified slice |

Full YAMBDA source:
`/root/work/mf-mdp-study-v1/data/public/yambda/flat/50m/listens.parquet`.
Pinned official revision `4dcfdd370180347ac75f6ece07d76cac196e3da4`.
Schema: `uid, timestamp, item_id, is_organic, played_ratio_pct,
track_length_seconds`. Only metadata was read for this inventory.
The existing study's prepared YAMBDA file selected 86 users /492,320 events;
that small pilot must not stand in for the full article benchmark.

VK source revision: `084a18386e149a454dd6dbe0123478e75c6b09ce`.
Prepared files are under `/root/work/mf-mdp-study-v1/data/public/`, names
`VK_IP_approx_v2.parquet` and `VK_UP_approx_v2.parquet`, with matching manifests.
Order is week plus original row ordinal, not an observed global timestamp.
An ordinal split must not silently be described as exact timestamp GTS.

Next replication decisions must preserve the article's distinction between
**top5000 recommendation candidates** and the **catalog used to train factors
and form the precision matrix**. Restricting the Gram matrix to those 5000 is
a different state convention. Repeated user-item events also require explicit
binary-versus-counted training semantics; the ML-1M diagnostics do not settle
that choice for the other datasets.

No new KuaiRec/YAMBDA/VK experiment is represented by the completed ML-1M tables.
