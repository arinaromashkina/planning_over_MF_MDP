"""Check executed source hashes and retain provenance for public-source snapshots."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "experiments/archive_comparison"))
from common import sha, write_json


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--evidence", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    checks, exceptions, inputs = [], [], []
    historical = ROOT / "outputs/archive_comparison/source_history/prepare_before_missing_time_fix.py"

    def check(relative, expected, origin):
        path = ROOT / relative
        if path.exists() and sha(path) == expected:
            state = "current"
        elif relative == "experiments/archive_comparison/prepare.py" and historical.exists() and sha(historical) == expected:
            state = "preserved historical preparer; reused previous dataset"
        else:
            raise AssertionError((origin, relative, expected, "source mismatch"))
        checks.append({"record": str(origin.relative_to(args.evidence)), "source": relative,
                       "sha256": expected, "status": state})

    for path in sorted(args.evidence.glob("*/*/config.json")):
        if not any(path.parent.parent.name.startswith(prefix) for prefix in
                   ("main_", "repeats_", "yambda_daily_", "ml_selected_", "ml_validation_grid_")):
            continue
        cfg = json.loads(path.read_text())
        prepared_name = Path(cfg.get("arguments", {}).get("prepared", f"ML-1M_{cfg.get('protocol', '')}")).name
        directories = [args.evidence.parent / name / prepared_name for name in
                       ("prepared_manifests", "previous_prepared_manifests")]
        prepared = next((p for p in directories if (p / "manifest.json").exists()), None)
        assert prepared is not None, (path, "prepared manifest missing")
        assert sha(prepared / "manifest.json") == cfg["input_manifest_sha256"], path
        manifest = json.loads((prepared / "manifest.json").read_text())
        assert sha(prepared / "metadata.json") == manifest["metadata.json"], prepared
        if "data" in cfg:
            assert json.loads((prepared / "metadata.json").read_text()) == cfg["data"], path
        inputs.append({"record": str(path.relative_to(args.evidence)), "prepared": prepared_name,
                       "manifest_sha256": cfg["input_manifest_sha256"]})
        if "archive_source_hashes" in cfg:
            assert cfg["archive_source_hashes"] == json.loads((ROOT / "research/archive_comparison/archive_source_hashes.json").read_text())
        for relative, digest in cfg.get("sources", {}).items():
            check(relative, digest, path)
        for field, name in (("repeat_runner_sha256", "repeats.py"),
                            ("profile_runner_sha256", "evaluate_profile.py"),
                            ("runner_sha256", "tune_ml.py")):
            if field in cfg:
                check(f"experiments/official_data/{name}", cfg[field], path)
        data = cfg.get("data", {})
        source = data.get("source", {})
        if "preparer_sha256" in source:
            check("experiments/official_data/prepare_official.py", source["preparer_sha256"], path)
        if "source_code_sha256" in data:
            name = "official_data/yambda_daily.py" if source.get("condition") == "official_benchmark_daily_boundaries" else "archive_comparison/prepare.py"
            check(f"experiments/{name}", data["source_code_sha256"], path)

    for path in sorted(args.evidence.glob("*/registered_grid.json")):
        cfg = json.loads(path.read_text())
        for relative, digest in cfg.get("sources", {}).items():
            if relative == "experiments/official_data/test_data.py" and sha(ROOT / relative) != digest:
                exceptions.append({"record": str(path.relative_to(args.evidence)), "source": relative,
                    "original_sha256": digest,
                    "reason": "Daily-boundary test added after the main grid launched; this file is not imported by the experiment runner."})
            else:
                check(relative, digest, path)
        if "runner_sha256" in cfg:
            check("experiments/official_data/tune_ml.py", cfg["runner_sha256"], path)

    args.output.mkdir(parents=True, exist_ok=True)
    expected = json.loads((ROOT / "research/official_data/download_manifest.json").read_text())
    downloaded = json.loads((ROOT / "research/official_data/verified_downloads.json").read_text())
    assert downloaded["manifest_sha256"] == sha(ROOT / "research/official_data/download_manifest.json")
    assert downloaded["revision"] == expected["revision"]
    assert len(downloaded["files"]) == len(expected["files"]) == 55
    assert {r["path"]: (r["sha256"], r["bytes"]) for r in downloaded["files"]} == {
        r["path"]: (r["sha256"], r["bytes"]) for r in expected["files"]}
    assert all(r["status"] in {"verified_existing", "verified_copy", "downloaded_and_verified"} for r in downloaded["files"])
    write_json(args.output / "source_audit.json", {"verified_source_records": len(checks),
        "prepared_input_records": len(inputs), "vk_downloaded_files_checked": 55,
        "unresolved_runtime_sources": [], "non_runtime_changes": exceptions,
        "records": checks, "prepared_inputs": inputs})
    sources = list((ROOT / "experiments/official_data").glob("*.py"))
    sources += list((ROOT / "experiments/archive_comparison").glob("*.py"))
    sources += [ROOT / f"src/mf_mdp/{name}" for name in ("reproduction.py", "mdp.py", "study/metrics.py")]
    write_json(args.output / "source_snapshot.json", {str(p.relative_to(ROOT)): sha(p) for p in sorted(sources)})
    public = ROOT / "outputs/official_data/source_audit"
    write_json(args.output / "public_source_snapshots.json", {
        "files": {str(p.relative_to(ROOT)): {"sha256": sha(p), "bytes": p.stat().st_size}
                  for p in sorted(public.rglob("*")) if p.is_file()},
        "article": {"path": "outputs/author_reproduction/inspection/arxiv_main.tex",
                    "sha256": sha(ROOT / "outputs/author_reproduction/inspection/arxiv_main.tex")},
        "yambda_revision": "4dcfdd370180347ac75f6ece07d76cac196e3da4",
        "vk_revision": "084a18386e149a454dd6dbe0123478e75c6b09ce",
        "kuai_release": "https://zenodo.org/records/18164998"})
    print(json.dumps({"verified_records": len(checks), "prepared_inputs": len(inputs),
                     "non_runtime_changes": len(exceptions), "unresolved": 0}))


if __name__ == "__main__":
    main()
