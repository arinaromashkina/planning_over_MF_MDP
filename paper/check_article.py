"""Check the built course manuscript (requires pypdf, no network or experiments)."""
from __future__ import annotations

import csv
import json
import re
from pathlib import Path

from pypdf import PdfReader


def main() -> None:
    root = Path(__file__).resolve().parent
    source = (root / "article.tex").read_text()
    bibliography = (root / "references.bib").read_text()
    keys = re.findall(r"@\w+\{([^,]+),", bibliography)
    cited = {key.strip() for group in re.findall(r"\\cite\w*\{([^}]+)\}", source) for key in group.split(",")}
    assert len(keys) == len(set(keys)) >= 25
    assert cited == set(keys), {"undefined": cited-set(keys), "unused": set(keys)-cited}
    assert r"\nocite" not in source
    abstract = re.search(r"\\begin\{abstract\}(.*?)\\end\{abstract\}", source, re.S).group(1)
    assert 200 <= len(abstract.split()) <= 250
    assert r"\cite" not in abstract
    labels = re.findall(r"\\label\{([^}]+)\}", source)
    assert len(labels) == len(set(labels))
    references = set(re.findall(r"\\(?:eqref|ref)\{([^}]+)\}", source))
    assert references <= set(labels)
    assert not re.search(r"\b(TODO|TBD|FIXME|XXX)\b", source)
    figures = re.findall(r"\\includegraphics(?:\[[^]]*\])?\{([^}]+)\}", source)
    assert len(figures) == len(set(figures)) == 6
    assert all((root / figure).is_file() for figure in figures)
    for label in ("fig:overview", "fig:aliasing", "fig:transfer"):
        assert label in references
    replay = json.loads((root / "evidence/replay_report_summary.json").read_text())
    assert replay["source_revision"] == "cdc7992"
    assert len(replay["replay_contrasts"]) == 6
    assert replay["evidence_level"].startswith("report-level")
    assert all(row["ci95"][0] <= row["mean"] <= row["ci95"][1]
               for row in replay["replay_contrasts"])
    with (root / "literature_review.csv").open(newline="") as handle:
        literature = list(csv.DictReader(handle))
    assert {row["key"] for row in literature} == set(keys)
    with (root / "mf_contrasts.csv").open(newline="") as handle:
        contrasts = list(csv.DictReader(handle))
    assert len(contrasts) == 24
    assert all(float(row["ci95_low"]) <= 0 <= float(row["ci95_high"]) for row in contrasts)
    cluster = json.loads((root / "evidence/cluster_verified.json").read_text())
    assert len(cluster) == 6
    primary = next(row for row in cluster if row["protocol"] == "lln" and row["K"] == 50)
    assert primary["n_users"] == 128 and primary["n_seed_user_pairs"] == 619
    assert abs(primary["contrasts"]["cluster_static|K50"]["mean"] - .017044270833333333) < 1e-12
    assert primary["contrasts"]["item_greedy|K0"]["ci95"][1] < 0
    with (root / "cluster_contrasts.csv").open(newline="") as handle:
        cluster_contrasts = list(csv.DictReader(handle))
    assert len(cluster_contrasts) == 24
    audit = json.loads((root / "evidence/h14_audit.json").read_text())
    assert audit["catalog_vs_item_probability_max_error_before_worker"] < 1e-6
    assert audit["catalog_vs_item_probability_max_error_after_worker"] > .5
    assert "excluded from confirmatory" in audit["h14_status"]
    log = (root / "article.log").read_text()
    assert not re.search(r"undefined|Overfull|Missing character|^!", log, re.M | re.I)
    compiled = (root / "article.bbl").read_text()
    assert len(re.findall(r"\\bibitem", compiled)) == len(keys)
    pages = [page.extract_text() for page in PdfReader(root / "article.pdf").pages]
    assert all(len(page) > 250 for page in pages)
    assert "Central University" in pages[0]
    assert all("Studio manuscript" not in page for page in pages)
    assert all("Published as a conference paper" not in page for page in pages)
    reference_page = next(i+1 for i, page in enumerate(pages) if re.search(r"(?:^|\n)REFERENCES\n", page))
    assert reference_page <= 10, f"Main text exceeds nine pages: references start on {reference_page}"
    assert not any("??" in page for page in pages)
    print(json.dumps({"status": "passed", "pdf_pages": len(pages),
                      "main_text_pages": reference_page-1, "cited_sources": len(keys),
                      "sources_2021_or_later": sum(int(row["year"]) >= 2021 for row in literature),
                      "figures": len(figures),
                      "abstract_words": len(abstract.split()), "primary_mf_contrasts": len(contrasts),
                      "matched_cluster_contrasts": len(cluster_contrasts),
                      "verified_scale_cells": len(json.loads((root / "evidence/leverage_verified.json").read_text())),
                      "h14_confirmatory_status": "excluded pending corrected rerun",
                      "unresolved_references": 0, "overfull_boxes": 0}, indent=2))


if __name__ == "__main__":
    main()
