"""Official YAMBDA benchmark time boundaries with the article's >=80% positives.

Keep the existing fixed-training-factor protocol: train before validation,
validation history added at test, no post-selection refit. This is a boundary
diagnostic, not a claim to execute the entire YAMBDA benchmark training code.
"""
import json
import os
from pathlib import Path
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed

import numpy as np
import pandas as pd
import scipy.sparse as sp

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "experiments/archive_comparison"))
from common import finish_manifest, sha, write_json
from verify import verify

TRAIN_END = 25823600
VALID_START = 25825400
VALID_END = 25911800
TEST_START = 25913600


def daily_window(times):
    result = np.full(len(times), -1, dtype=np.int8)
    result[times < TRAIN_END] = 0
    result[(times >= VALID_START) & (times < VALID_END)] = 1
    result[times >= TEST_START] = 2
    return result


def prepare(directory):
    source = Path("/root/work/mf-mdp-study-v1/data/public/yambda/flat/50m/listens.parquet")
    frame = pd.read_parquet(source, columns=["uid", "item_id", "timestamp", "played_ratio_pct"])
    frame = frame.loc[frame.played_ratio_pct >= 80, ["uid", "item_id", "timestamp"]]
    raw_users, users = np.unique(frame.uid.to_numpy(), return_inverse=True)
    raw_items, items = np.unique(frame.item_id.to_numpy(), return_inverse=True)
    times = frame.timestamp.to_numpy(dtype=np.int64)
    del frame
    users, items = users.astype(np.int32), items.astype(np.int32)
    order = np.lexsort((times, users))
    users, items, times = users[order], items[order], times[order]
    del order
    window = daily_window(times)
    directory.mkdir(parents=True, exist_ok=False)
    counts = {}
    for label, code in (("history", 0), ("valid", 1), ("test", 2)):
        selected = window == code
        u, i = users[selected], items[selected]
        counts[label] = np.bincount(u, minlength=len(raw_users))
        np.save(directory / f"{label}_items.npy", i)
        np.save(directory / f"{label}_offsets.npy", np.r_[0, np.cumsum(counts[label])].astype(np.int64))
        if label == "history":
            train = sp.csr_matrix((np.ones(len(u)), (u, i)), shape=(len(raw_users), len(raw_items)))
        del u, i, selected
    train.sort_indices()
    sp.save_npz(directory / "train.npz", train, compressed=False)
    popularity = np.asarray(train.sum(0)).ravel()
    active = np.flatnonzero(popularity > 0)
    pool = active[np.lexsort((active, -popularity[active]))][:5000]
    np.save(directory / "pool.npy", np.sort(pool))
    eligible = {}
    for stage in ("valid", "test"):
        ids = np.flatnonzero((counts["history"] >= 3) & (counts[stage] > 0))
        eligible[stage] = len(ids)
        np.save(directory / f"{stage}_users.npy", ids)
    for name, array in (("raw_user_ids", raw_users), ("raw_item_ids", raw_items)):
        np.save(directory / f"{name}.npy", array)
    meta = {"dataset": "YAMBDA", "protocol": "GTS", "n_users": len(raw_users), "n_items": len(raw_items),
        "positive_events": len(users), "train_events": int(counts["history"].sum()),
        "train_unique_pairs": train.nnz, "active_items": len(active), "candidate_items": len(pool),
        "valid_events": int(counts["valid"].sum()), "test_events": int(counts["test"].sum()),
        "gap_events": int((window < 0).sum()), "eligible": eligible,
        "cutoff": {"train_end_exclusive": TRAIN_END, "valid_start": VALID_START,
                   "valid_end_exclusive": VALID_END, "test_start": TEST_START},
        "source": {"path": str(source), "sha256": sha(source), "revision": "4dcfdd370180347ac75f6ece07d76cac196e3da4",
                   "condition": "official_benchmark_daily_boundaries", "positive": "played_ratio_pct>=80, article rule",
                   "constants_sha256": sha(ROOT / "outputs/yambda_official_code/constants.py")},
        "feedback": "counts per user-item, c=1+40*count, binary target p=1",
        "targets": "all distinct holdout positives, including seen and out-of-pool",
        "training": "fixed before validation; no final refit; gap events excluded from roots",
        "source_code_sha256": sha(__file__)}
    write_json(directory / "metadata.json", meta)
    finish_manifest(directory)
    print("PREPARED", meta, flush=True)


def main():
    prepared = ROOT / "data/prepared/YAMBDA_daily_GTS"
    prepare(prepared)
    output = ROOT / "outputs/yambda_daily_20261216"
    output.mkdir(parents=True, exist_ok=False)
    environment = os.environ.copy()
    environment.update(OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", PYTHONPATH=str(ROOT / "src"))

    def run(seed):
        records = []
        for policy in ("exclude", "allow"):
            name = f"YAMBDA_daily_{policy}_GTS_seed{seed}"
            destination = output / name
            if policy == "exclude":
                command = [sys.executable, str(ROOT / "experiments/archive_comparison/matched.py"),
                    "--archive", str(ROOT / "vendor_archive"), "--prepared", str(prepared),
                    "--seed", str(seed), "--output", str(destination)]
            else:
                command = [sys.executable, str(Path(__file__).with_name("repeats.py")),
                    "--reference", str(output / f"YAMBDA_daily_exclude_GTS_seed{seed}"),
                    "--prepared", str(prepared), "--output", str(destination)]
            print("START", name, flush=True)
            with (output / f"{name}.log").open("w") as log:
                code = subprocess.call(command, stdout=log, stderr=subprocess.STDOUT, env=environment)
            result = {"job": name, "condition": f"YAMBDA_daily_{policy}", "exit_code": code, "seed": seed}
            if code == 0:
                try:
                    result["verification"] = verify(destination)
                except Exception as exc:
                    result.update(exit_code=1, verification_error=str(exc))
            write_json(output / f"{name}.exit.json", result)
            records.append(result)
            print("END", result, flush=True)
            if result["exit_code"]:
                break
        return records

    with ThreadPoolExecutor(max_workers=2) as executor:
        results = [row for future in as_completed([executor.submit(run, seed) for seed in range(3)]) for row in future.result()]
    write_json(output / "queue.json", results)
    code = int(len(results) != 6 or any(r["exit_code"] for r in results))
    (output / "exit_code").write_text(f"{code}\n")
    raise SystemExit(code)


if __name__ == "__main__":
    main()
