"""Independent scalar retrieval metrics and immutable artifact checks."""
import argparse
import json
import math
from pathlib import Path

from common import sha, write_json


def verify(directory: Path) -> dict:
    manifest = json.loads((directory / "manifest.json").read_text())
    for name, digest in manifest.items():
        assert sha(directory / name) == digest, (directory, name)
    rows_checked, worst = 0, 0.
    for path in directory.glob("*_rankings.jsonl"):
        stage = path.name.removesuffix("_rankings.jsonl")
        totals, counts, cohorts = {}, {}, {}
        with path.open() as f:
            for line in f:
                row = json.loads(line)
                rec, target = row["ranking"], set(row["targets"])
                assert target and len(rec) <= 10 and len(set(rec)) == len(rec)
                hits = [int(i in target) for i in rec]
                idcg = sum(1 / math.log2(i + 2) for i in range(min(10, len(target))))
                expected = {"recall": sum(hits) / len(target),
                            "ndcg": sum(h / math.log2(i + 2) for i, h in enumerate(hits)) / idcg}
                method = row["method"]
                totals.setdefault(method, {"recall": 0., "ndcg": 0.})
                counts[method] = counts.get(method, 0) + 1
                cohorts.setdefault(method, set())
                assert row["user"] not in cohorts[method], "Duplicated user-method record"
                cohorts[method].add(row["user"])
                for metric, value in expected.items():
                    error = abs(row[metric] - value)
                    assert error < 1e-12
                    worst = max(worst, error)
                    totals[method][metric] += value
                rows_checked += 1
        assert all(cohort == next(iter(cohorts.values())) for cohort in cohorts.values()), "Unmatched cohorts"
        aggregate = json.loads((directory / f"{stage}_metrics.json").read_text())
        for method, sums in totals.items():
            assert aggregate[method]["n_users"] == counts[method]
            for metric, value in sums.items():
                error = abs(aggregate[method][metric] - value / counts[method])
                assert error < 1e-12
                worst = max(worst, error)
    result = {"ranking_rows_checked": rows_checked, "hashes_checked": len(manifest), "max_error": worst}
    write_json(directory / "verification.json", result)
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("directories", nargs="+")
    args = p.parse_args()
    for path in args.directories:
        print(path, verify(Path(path)))
