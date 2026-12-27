"""Export safe input identities and run manifests without user-level data."""
import json
import importlib.metadata
import platform
import sys
from shared import ROOT, CONDITIONS, prepared, factor_path, sha, sources, write_json


def read(path):
    return json.loads(path.read_text())


def main():
    result = dict(inputs={}, factors={}, jobs={}, runtime_sources=sources(),
                  environment=dict(python=sys.version,platform=platform.platform(),
                      packages={name:importlib.metadata.version(name) for name in
                                ("numpy","scipy","implicit","pandas","pyarrow")}))
    for condition in CONDITIONS:
        path = prepared(condition)
        strength = ROOT/"data/strengths"/condition
        result["inputs"][condition] = dict(
            prepared_path=str(path), manifest_sha256=sha(path/"manifest.json"),
            manifest=read(path/"manifest.json"), metadata=read(path/"metadata.json"),
            strength_manifest=read(strength/"manifest.json"),
            strength_metadata=read(strength/"metadata.json"))
        for seed in range(3):
            factor = factor_path(condition, seed)
            cfg = read(factor.parent/"config.json")
            result["factors"][condition+"_seed"+str(seed)] = dict(
                path=str(factor), sha256=sha(factor), mf=cfg["mf"],
                training_manifest_sha256=sha(factor.parent/"manifest.json"),
                checkpoint=read(factor.parent/"selection.json")["epoch"])
        for stage, seeds in (("valid", (0,)), ("test", (0,1,2))):
            for seed in seeds:
                job = f"{condition}_{stage}_seed{seed}"
                path = ROOT/"outputs/evaluation"/job
                record = read(ROOT/"outputs/audit"/job/"record.json")
                result["jobs"][job] = dict(
                    exit=read(path.parent/(job+".exit.json")), status=read(path/"status.json"),
                    manifest=read(path/"manifest.json"),
                    config_sha256=sha(path/"config.json"),
                    n_users=len(record["users"]), n_search_users=len(record["search_users"]),
                    ranking_rows=record["ranking_rows"],
                    audit_record_sha256=sha(ROOT/"outputs/audit"/job/"record.json"))
    assert (ROOT/"outputs/evaluation/exit_code").read_text().strip() == "0"
    assert read(ROOT/"outputs/audit/status.json")["completed"] == 40
    result["evaluation_exit_code"] = 0
    result["audit_completed"] = 40
    result["formula_tests_sha256"] = sha(ROOT/"experiments/als_vs_ials/test_formulas.py")
    write_json(ROOT/"research/als_vs_ials/provenance.json", result)


if __name__ == "__main__":
    main()
