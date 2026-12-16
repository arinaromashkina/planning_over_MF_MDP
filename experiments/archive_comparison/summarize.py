"""Rebuild comparison tables from verified per-user predictions (NumPy only).

Large factors remain on the compute server. Their hashes were checked by the
server verifier; this script checks every downloaded manifest artifact and
independently recomputes both ranking metrics before aggregating them.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
import csv
import json
import math
from pathlib import Path

import numpy as np

from common import sha, write_json

DATASETS = ("ML-1M", "KuaiRec", "VK_IP", "VK_UP", "YAMBDA")
METHODS = (
    "archive_static_dot", "archive_greedy_dot", "archive_mcts_blend",
    "paper_static_dot", "paper_static_cos", "paper_plan1_pre_dot",
    "paper_plan1_pre_cos", "paper_plan1_post_dot", "paper_plan1_post_cos", "paper_mcts",
)
LABELS = {
    "archive_static_dot": "Архив: без планирования, dot",
    "archive_greedy_dot": "Архив: жадная последовательность",
    "archive_mcts_blend": "Архив: дерево MCTS + смешивание",
    "paper_static_dot": "Формулы статьи: без планирования, dot",
    "paper_static_cos": "Формулы статьи: без планирования, cosine",
    "paper_plan1_pre_dot": "Формулы статьи: Plan-1, dot до перехода",
    "paper_plan1_pre_cos": "Формулы статьи: Plan-1, cosine до перехода",
    "paper_plan1_post_dot": "Формулы статьи: Plan-1, dot после перехода",
    "paper_plan1_post_cos": "Формулы статьи: Plan-1, cosine после перехода",
    "paper_mcts": "Формулы статьи: дерево MCTS",
}
PUBLISHED = {
    "Static-dot": "Опубликовано: без планирования, dot",
    "Plan-1-cos": "Опубликовано: Plan-1, cosine",
    "Plan-K-cos": "Опубликовано: дерево MCTS",
    "Plan-1-dot": "Опубликовано: Plan-1, dot",
}
CONTRASTS = (
    ("archive_mcts_blend", "archive_static_dot"),
    ("archive_greedy_dot", "archive_static_dot"),
    ("paper_static_dot", "archive_static_dot"),
    ("paper_static_cos", "paper_static_dot"),
    ("paper_plan1_pre_cos", "paper_static_cos"),
    ("paper_mcts", "paper_plan1_pre_cos"),
    ("paper_mcts", "paper_static_cos"),
    ("paper_mcts", "archive_mcts_blend"),
    ("paper_plan1_pre_cos", "paper_static_dot"),
)


def read_json(path: Path):
    return json.loads(path.read_text())


def write_csv(path: Path, rows: list[dict]):
    if not rows:
        return
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def load_job(path: Path) -> tuple[dict, list[dict], dict]:
    config = read_json(path / "config.json")
    assert read_json(path / "status.json")["stage"] == "completed", path
    verification = read_json(path / "verification.json")
    manifest = read_json(path / "manifest.json")
    checked, omitted = [], []
    for name, digest in manifest.items():
        if (path / name).exists():
            assert sha(path / name) == digest, (path, name, "transfer hash mismatch")
            checked.append(name)
        else:
            assert name == "factors.npy", (path, name, "missing artifact")
            omitted.append(name)
    test_rows, n_rows = [], 0
    for stage in ("valid", "test"):
        filename = path / f"{stage}_rankings.jsonl"
        if not filename.exists():
            assert stage == "valid" and "mf" not in config
            continue
        rows = [json.loads(line) for line in filename.read_text().splitlines()]
        groups = defaultdict(list)
        for row in rows:
            rec, targets = row["ranking"], set(row["targets"])
            assert targets and len(set(rec)) == len(rec) and len(rec) <= 10
            dcg = sum(1 / math.log2(k + 2) for k, item in enumerate(rec) if item in targets)
            idcg = sum(1 / math.log2(k + 2) for k in range(min(10, len(targets))))
            assert abs(row["recall"] - len(set(rec) & targets) / len(targets)) < 1e-12
            assert abs(row["ndcg"] - dcg / idcg) < 1e-12
            groups[row["method"]].append(row)
        aggregate = read_json(path / f"{stage}_metrics.json")
        reference = None
        for method, group in groups.items():
            users = {r["user"]: r["targets"] for r in group}
            assert len(users) == len(group) == aggregate[method]["n_users"]
            if reference is None:
                reference = users
            assert reference == users, (path, "users or targets differ between methods")
            for metric in ("recall", "ndcg"):
                assert abs(np.mean([r[metric] for r in group]) - aggregate[method][metric]) < 1e-12
        if "mf" in config:
            assert set(reference) == set(config["cohorts"][stage])
        if stage == "test":
            expected = set(METHODS) if "mf" in config else {"static", "greedy", "mcts"}
            assert set(groups) == expected, (path, "missing test method")
            test_rows = rows
        n_rows += len(rows)
    assert n_rows == verification["ranking_rows_checked"]
    return config, test_rows, {"job": path.name, "rows_checked": n_rows,
        "downloaded_hashes_checked": len(checked), "server_only_artifacts": ",".join(omitted),
        "manifest_sha256": sha(path / "manifest.json"),
        "config_sha256": sha(path / "config.json"),
        "verification_sha256": sha(path / "verification.json")}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--results", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--targets", type=Path, default=Path("research/reproduction/paper_targets.csv"))
    parser.add_argument("--archive-targets", type=Path, default=Path("research/archive_comparison/archive_saved_metrics.csv"))
    parser.add_argument("--allow-partial", action="store_true", help="Diagnostic only; mark output incomplete")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    all_rows, per_seed, provenance, coverage, tree, selected = {}, [], [], [], [], []
    metadata, completed, common_roots, prepared_manifests = {}, {}, {}, {}
    for track, folder, expected_count in (("native", "native_20261216", 13),
                                          ("matched", "matched_20261216", 30)):
        queue = args.results / folder
        exits = sorted(queue.glob("*.exit.json"))
        if not args.allow_partial:
            assert len(exits) == expected_count and (queue / "exit_code").read_text().strip() == "0"
        completed[track] = len(exits)
        for exit_path in exits:
            status = read_json(exit_path)
            assert status["exit_code"] == 0, status
            directory = queue / status["job"]
            config, rows, proof = load_job(directory)
            dataset = config["data"]["dataset"] if track == "matched" else config["arguments"]["dataset"]
            protocol = config["data"]["protocol"] if track == "matched" else "native-last5"
            seed = config["arguments"]["seed"]
            key = dataset, protocol, seed
            assert (track, *key) not in all_rows
            all_rows[track, *key] = rows
            provenance.append({"track": track, **proof})
            groups = defaultdict(list)
            for row in rows:
                groups[row["method"]].append(row)
            for method, group in groups.items():
                per_seed.append({"track": track, "dataset": dataset, "protocol": protocol, "seed": seed,
                                 "method": method, "n_users": len(group),
                                 **{m: float(np.mean([r[m] for r in group])) for m in ("recall", "ndcg")}})
            if track != "matched":
                continue
            meta_key = f"{dataset}/{protocol}"
            if meta_key in metadata:
                assert metadata[meta_key] == config["data"]
                assert prepared_manifests[meta_key] == config["input_manifest_sha256"]
            metadata[meta_key] = config["data"]
            prepared_manifests[meta_key] = config["input_manifest_sha256"]
            diagnostic = groups["paper_mcts"]
            roots = {r["user"]: {k: r[k] for k in ("targets", "history_events", "history_items",
                                                   "targets_seen", "targets_in_pool", "reachable_recall_max")}
                     for r in diagnostic}
            if meta_key in common_roots:
                assert common_roots[meta_key] == roots, "Cohorts/roots changed across seeds"
            common_roots[meta_key] = roots
            if seed == 0:
                nt = sum(len(r["targets"]) for r in diagnostic)
                coverage.append({"dataset": dataset, "protocol": protocol, "test_users": len(diagnostic),
                    "valid_users": len(config["cohorts"]["valid"]),
                    "eligible_test_users": config["data"]["eligible"]["test"],
                    "candidate_items": config["data"]["candidate_items"],
                    "catalog_items": config["data"]["n_items"],
                    "mean_unique_targets": nt / len(diagnostic),
                    "target_seen_fraction_micro": sum(r["targets_seen"] for r in diagnostic) / nt,
                    "target_in_pool_fraction_micro": sum(r["targets_in_pool"] for r in diagnostic) / nt,
                    "max_possible_mean_recall_at10": float(np.mean([r["reachable_recall_max"] for r in diagnostic]))})
            tree.append({"dataset": dataset, "protocol": protocol, "seed": seed,
                "test_users": len(diagnostic),
                "mean_searched_length": float(np.mean([r["tree"]["searched_length"] for r in diagnostic])),
                "mean_greedy_tail_length": float(np.mean([r["tree"]["tail_length"] for r in diagnostic])),
                "full_searched_path_fraction": float(np.mean([r["tree"]["searched_length"] == 10 for r in diagnostic])),
                "ranking_identical_to_static_cos_fraction": float(np.mean([
                    r["ranking"] == next(x["ranking"] for x in groups["paper_static_cos"] if x["user"] == r["user"])
                    for r in diagnostic]))})
            selection = read_json(directory / "selection.json")
            selected.append({"dataset": dataset, "protocol": protocol, "seed": seed,
                             **selection["eta"], "c_uct": selection["c_uct"]})

    if not args.allow_partial:
        expected = {("matched", dataset, protocol, seed) for dataset in DATASETS
                    for protocol in ("LLN", "GTS") for seed in range(3)}
        expected |= {("native", dataset, "native-last5", seed)
                     for dataset in ("ML-1M", "KuaiRec", "YAMBDA-likes", "VK-archive") for seed in range(3)}
        expected.add(("native", "ML-100k", "native-last5", 0))
        assert set(all_rows) == expected, "Incomplete or unexpected dataset/protocol/seed grid"

    aggregates = []
    grouped = defaultdict(list)
    for row in per_seed:
        grouped[row["track"], row["dataset"], row["protocol"], row["method"]].append(row)
    for (track, dataset, protocol, method), group in grouped.items():
        seeds = sorted(r["seed"] for r in group)
        if not args.allow_partial:
            assert seeds == ([0] if dataset == "ML-100k" else [0, 1, 2])
        result = {"track": track, "dataset": dataset, "protocol": protocol, "method": method,
                  "n_seeds": len(group), "n_users_min": min(r["n_users"] for r in group),
                  "n_users_max": max(r["n_users"] for r in group)}
        for metric in ("recall", "ndcg"):
            values = [r[metric] for r in group]
            result[metric] = float(np.mean(values))
            result[f"{metric}_sd"] = float(np.std(values, ddof=1)) if len(values) > 1 else ""
        aggregates.append(result)

    paired = []
    for dataset in DATASETS:
        for protocol in ("LLN", "GTS"):
            keys = [("matched", dataset, protocol, seed) for seed in range(3)]
            if not all(key in all_rows for key in keys):
                continue
            index = [{(r["method"], r["user"]): r for r in all_rows[key]} for key in keys]
            users = sorted({r["user"] for r in all_rows[keys[0]]})
            rng = np.random.default_rng(20261216)
            bootstrap = rng.integers(len(users), size=(10000, len(users)))
            for method, baseline in CONTRASTS:
                for metric in ("recall", "ndcg"):
                    diff = np.mean([[idx[method, u][metric] - idx[baseline, u][metric] for u in users]
                                    for idx in index], axis=0)
                    lo, hi = np.quantile(diff[bootstrap].mean(axis=1), [.025, .975])
                    paired.append({"dataset": dataset, "protocol": protocol, "method": method,
                        "baseline": baseline, "metric": metric, "n_users": len(users), "n_seeds": 3,
                        "mean_difference": float(np.mean(diff)), "ci95_low": float(lo), "ci95_high": float(hi),
                        "unit": "user; average seeds before bootstrap", "bootstrap_draws": 10000})

    with args.targets.open() as handle:
        targets = list(csv.DictReader(handle))
    target_index = {(r["dataset"], r["protocol"], r["method"]): r for r in targets}
    assert len(target_index) == len(targets) == 40
    aggregate_index = {(r["dataset"], r["protocol"], r["method"]): r for r in aggregates if r["track"] == "matched"}
    published_gaps = []
    mapping = {"paper_static_dot": "Static-dot", "paper_plan1_pre_cos": "Plan-1-cos",
               "paper_mcts": "Plan-K-cos", "paper_plan1_pre_dot": "Plan-1-dot"}
    for row in aggregates:
        if row["track"] != "matched" or row["method"] not in mapping:
            continue
        target = target_index[row["dataset"], row["protocol"], mapping[row["method"]]]
        published_gaps.append({"dataset": row["dataset"], "protocol": row["protocol"], "method": row["method"],
            **{f"{m}_{label}": value for m in ("recall", "ndcg") for label, value in (
                ("run", row[m]), ("published", float(target[m])), ("difference", row[m] - float(target[m])))},
            "comparable_conditions_verified": False})

    tables = ["# Сравнительные таблицы", "", "Наши запуски: среднее ± SD по трём seed; @10, больше — лучше.",
              "Строки «Опубликовано» перенесены из статьи вместе с её SD.",
              "VK в запусках — **приближения**; статья использует собственные срезы.", ""]
    if args.allow_partial:
        tables += ["**НЕПОЛНАЯ промежуточная сводка; не использовать как итоговую.**", ""]
    main_methods = [m for m in METHODS if m not in ("paper_plan1_pre_dot", "paper_plan1_post_dot", "paper_plan1_post_cos")]
    for protocol in ("LLN", "GTS"):
        for metric in ("recall", "ndcg"):
            tables += [f"## {protocol}: {'Recall' if metric == 'recall' else 'nDCG'}@10", "",
                "| Источник и метод | ML-1M | KuaiRec | VK_IP (запуски: approx) | VK_UP (запуски: approx) | YAMBDA |",
                "|---|---:|---:|---:|---:|---:|"]
            for method in ("Static-dot", "Plan-1-cos", "Plan-K-cos", *main_methods):
                label = PUBLISHED.get(method, LABELS.get(method))
                values = []
                for dataset in DATASETS:
                    entry = (target_index if method in PUBLISHED else aggregate_index).get((dataset, protocol, method))
                    values.append("—" if entry is None else f"{float(entry[metric]):.4f} ± {float(entry[metric + '_sd']):.4f}" if entry[metric + '_sd'] != "" else f"{entry[metric]:.4f} (1 seed)")
                tables.append("| " + " | ".join([label, *values]) + " |")
            tables.append("")
    tables += ["## Все варианты Plan-1", "", "Один шаг: оценивается каждый кандидат, обновления между выбранными кандидатами нет.",
               "`pre` — сходство до воображаемого добавления, `post` — после; оба варианта включают бонус устойчивости.", "",
               "| Датасет | Протокол | Метод | Recall@10 | nDCG@10 |", "|---|---|---|---:|---:|"]
    for dataset in DATASETS:
        for protocol in ("LLN", "GTS"):
            for method in ("Plan-1-dot", "paper_plan1_pre_dot", "paper_plan1_post_dot", "paper_plan1_post_cos"):
                entry = (target_index if method in PUBLISHED else aggregate_index).get((dataset, protocol, method))
                if entry is None:
                    continue
                values = [f"{float(entry[m]):.4f} ± {float(entry[m + '_sd']):.4f}" if entry[m + '_sd'] != "" else f"{entry[m]:.4f} (1 seed)" for m in ("recall", "ndcg")]
                display = dataset + (" approx" if dataset.startswith("VK_") and method not in PUBLISHED else "")
                tables.append("| " + " | ".join([display, protocol, PUBLISHED.get(method, LABELS.get(method)), *values]) + " |")
    (args.output / "tables_ru.md").write_text("\n".join(tables) + "\n")
    native_tables = ["# Отдельный запуск исходного архива", "",
        "Исходные загрузчики, фильтры, last-5 и выбор 150 пользователей; это другие условия, чем в общем сравнении.",
        "На каждом seed меняются и факторы, и выбор пользователей. ML-100k — один контрольный запуск.", "",
        "| Данные архива | Метод | Recall@10 | nDCG@10 |", "|---|---|---:|---:|"]
    native_labels = {"static": "Без планирования, dot", "greedy": "Жадная последовательность", "mcts": "Дерево MCTS + смешивание"}
    for row in aggregates:
        if row["track"] == "native":
            values = [f"{row[m]:.4f} ± {row[m + '_sd']:.4f}" if row["n_seeds"] == 3 else f"{row[m]:.4f} (1 seed)" for m in ("recall", "ndcg")]
            native_tables.append("| " + " | ".join([row["dataset"], native_labels[row["method"]], *values]) + " |")
    native_tables += ["", "## Проверка сохранённых результатов архива", "",
        "Сравниваем seed=0 с исходным CSV или сохранённой ячейкой ноутбука. Значения округлены до четырёх знаков, как в архиве.", "",
        "| Данные | Метод | Сохранено: Recall / nDCG | Перезапуск: Recall / nDCG | Совпало после округления |",
        "|---|---|---:|---:|---|"]
    native_index = {(r["dataset"], r["method"]): r for r in per_seed if r["track"] == "native" and r["seed"] == 0}
    saved_comparison = []
    with args.archive_targets.open() as handle:
        for saved in csv.DictReader(handle):
            run = native_index.get((saved["dataset"], saved["method"]))
            if run is None:
                continue
            same = all(f"{run[m]:.4f}" == f"{float(saved[m]):.4f}" for m in ("recall", "ndcg"))
            saved_comparison.append({"dataset": saved["dataset"], "method": saved["method"],
                "saved_recall": float(saved["recall"]), "saved_ndcg": float(saved["ndcg"]),
                "run_recall": run["recall"], "run_ndcg": run["ndcg"], "matches_4dp": same})
            values = [" / ".join(f"{float(row[m]):.4f}" for m in ("recall", "ndcg")) for row in (saved, run)]
            native_tables.append("| " + " | ".join([saved["dataset"], native_labels[saved["method"]], *values, "да" if same else "нет"]) + " |")
    (args.output / "native_tables_ru.md").write_text("\n".join(native_tables) + "\n")
    for filename, rows in (("per_seed.csv", per_seed), ("aggregate.csv", aggregates),
                           ("paired_differences.csv", paired), ("coverage.csv", coverage),
                           ("tree_diagnostics.csv", tree), ("selected_parameters.csv", selected),
                           ("published_gaps.csv", published_gaps), ("artifact_verification.csv", provenance),
                           ("archive_saved_comparison.csv", saved_comparison)):
        write_csv(args.output / filename, rows)
    write_json(args.output / "dataset_metadata.json", metadata)
    write_json(args.output / "summary_verification.json", {
        "complete": not args.allow_partial, "completed_jobs": completed,
        "ranking_rows_recomputed": sum(p["rows_checked"] for p in provenance),
        "downloaded_artifact_hashes_checked": sum(p["downloaded_hashes_checked"] for p in provenance),
        "factor_hash_check": "server verification.json; factors excluded from local transfer",
        "paper_targets_sha256": sha(args.targets), "aggregator_sha256": sha(__file__),
        "archive_targets_sha256": sha(args.archive_targets),
        "fixed_roots_across_methods_and_seeds": True,
        "paired_interval_scope": "exploratory user bootstrap; conditional on these three trained seeds and slices"})
    print(json.dumps(read_json(args.output / "summary_verification.json"), indent=2))


if __name__ == "__main__":
    main()
