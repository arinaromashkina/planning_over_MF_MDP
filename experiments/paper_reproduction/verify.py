"""Independent stdlib check of saved rankings, aggregates and artifact hashes."""
import argparse
import hashlib
import json
import math
from pathlib import Path


def verify(root):
    manifest = json.loads((root / "manifest.json").read_text())
    for name, expected in manifest.items():
        assert hashlib.sha256((root / name).read_bytes()).hexdigest() == expected, name
    rows_checked, worst = 0, 0.
    for split in ("valid", "test"):
        totals, counts = {}, {}
        with (root / f"{split}_rankings.jsonl").open() as f:
            for line in f:
                row = json.loads(line)
                ranking, targets = row["ranking"], set(row["targets"])
                assert targets and len(ranking) <= 10 and len(set(ranking)) == len(ranking)
                hits = [int(i in targets) for i in ranking]
                ideal = sum(1 / math.log2(i + 2) for i in range(min(10, len(targets))))
                expected = {"recall": sum(hits) / len(targets),
                            "ndcg": sum(h / math.log2(i + 2) for i, h in enumerate(hits)) / ideal,
                            "capped_recall_legacy": sum(hits) / min(10, len(targets))}
                method = row["method"]
                totals.setdefault(method, {k: 0. for k in expected})
                counts[method] = counts.get(method, 0) + 1
                for key, value in expected.items():
                    error = abs(row[key] - value)
                    assert error < 1e-12, (method, key, error)
                    worst = max(worst, error)
                    totals[method][key] += value
                rows_checked += 1
        metrics = json.loads((root / f"{split}_metrics.json").read_text())
        for method, sums in totals.items():
            assert metrics[method]["n_users"] == counts[method]
            for key, value in sums.items():
                error = abs(value / counts[method] - metrics[method][key])
                assert error < 1e-12, (method, key, error)
                worst = max(worst, error)
    result = {"rows_checked": rows_checked, "hashes_checked": len(manifest), "max_error": worst}
    (root / "verification.json").write_text(json.dumps(result, indent=2) + "\n")
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("directories", nargs="+")
    args = p.parse_args()
    for directory in args.directories:
        print(directory, verify(Path(directory)))
