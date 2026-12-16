"""Export the verified tree/GRPO comparison for the manuscript (stdlib only)."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--batch", required=True)
    parser.add_argument("--out", default="research/report/tree_grpo")
    args = parser.parse_args()
    batch, out = Path(args.batch), Path(args.out)
    assert json.loads((batch / "queue_exit.json").read_text())["exit_code"] == 0
    out.mkdir(parents=True, exist_ok=True)
    summaries, contrasts, sources, counts = [], [], {}, {}
    for dataset, expected_users in [("ML-1M", 481), ("KuaiRec", 1000)]:
        run = batch / dataset
        manifest = json.loads((run / "manifest.json").read_text())
        verification = json.loads((run / "verification.json").read_text())
        checks = json.loads((run / "checks.json").read_text())
        assert manifest["status"] == "completed" and verification["status"] == "passed"
        assert checks["full_cohort"] and not checks["test_evaluated"]
        assert checks["all_static_rankings_identical"] and checks["roots"] == expected_users
        for artifact in manifest["outputs"]:
            path = run / artifact["path"]
            assert sha(path) == artifact["sha256"], path
            sources[str(path)] = artifact["sha256"]
        sources[str(run / "manifest.json")] = sha(run / "manifest.json")
        sources[str(run / "verification.json")] = sha(run / "verification.json")
        rows = list(csv.DictReader((run / "summary.csv").open()))
        assert all(int(r["users"]) == expected_users for r in rows)
        assert {r["method_id"] for r in rows} == {"Static-dot", "Static-cos", "Plan1-cos", "PlanK-study"}
        summaries.extend(rows)
        contrasts.extend(csv.DictReader((run / "contrasts.csv").open()))
        counts[dataset] = expected_users
    for name, rows in [("summary", summaries), ("contrasts", contrasts)]:
        with (out / f"{name}.csv").open("w") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)
    coverage = {"verified_datasets": ["ML-1M", "KuaiRec"], "users": counts,
                "full_cohorts": True, "test_evaluated": False, "factor_seed": 17,
                "policy_seeds": [17, 41, 97], "tree_evaluations_per_user": 1,
                "depth": 3, "paths": 128, "width": 20,
                "static_rankings_match_all_policy_seeds": True}
    (out / "coverage.json").write_text(json.dumps(coverage, indent=2) + "\n")
    (out / "sources.json").write_text(json.dumps({"sources": sources, "reporter_sha256": sha(Path(__file__))}, indent=2) + "\n")
    print(f"Exported {len(summaries)} method rows and {len(contrasts)} paired comparisons")


if __name__ == "__main__":
    main()
