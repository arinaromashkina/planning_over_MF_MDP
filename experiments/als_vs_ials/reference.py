"""Extract published means/SDs from the locally supplied arXiv-v2 text."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import re


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--text", type=Path, required=True)
    parser.add_argument("--pdf", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    text = args.text.read_text()
    table = text.split("Table 1: Final test results", 1)[1].split("history\nroot", 1)[0]
    rows = []
    for protocol in ("LLN", "GTS"):
        marker = "Protocol 1:" if protocol == "LLN" else "Protocol 2:"
        segment = table.split(marker, 1)[1]
        if protocol == "LLN":
            segment = segment.split("Protocol 2:", 1)[0]
        for dataset in ("ML-1M", "KuaiRec", "VK_IP", "VK_UP", "YAMBDA"):
            part = segment.split(dataset, 1)[1]
            values = re.findall(r"(\.\d+)[∗\s]*±(\.\d+)", part)[:6]
            assert len(values) == 6, (dataset, protocol)
            for j, method in enumerate(("Static", "Plan-1", "Plan-K")):
                recall, recall_sd = map(float, values[j])
                ndcg, ndcg_sd = map(float, values[j+3])
                rows.append(dict(condition=dataset+"_"+protocol, method=method,
                                 recall=recall, recall_sd=recall_sd, ndcg=ndcg, ndcg_sd=ndcg_sd))
    assert len(rows) == 30
    args.output.mkdir(parents=True, exist_ok=True)
    with (args.output/"paper_reference.csv").open("w") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    evidence = dict(source="arXiv:2607.02115v2, Table 1, page 4",
                    pdf_sha256=hashlib.sha256(args.pdf.read_bytes()).hexdigest(),
                    text_sha256=hashlib.sha256(args.text.read_bytes()).hexdigest(),
                    extractor_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                    rows=len(rows))
    (args.output/"paper_reference_source.json").write_text(json.dumps(evidence, indent=2)+"\n")


if __name__ == "__main__":
    main()
