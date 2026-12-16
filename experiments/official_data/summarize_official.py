"""Verify official-source runs and compare with frozen earlier runs and publication."""
from __future__ import annotations

import argparse
from collections import defaultdict
import csv
import json
import math
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "experiments/archive_comparison"))
from common import sha, write_json
from summarize import DATASETS, LABELS, METHODS, PUBLISHED, load_job, write_csv


def mean_sd(values):
    return float(np.mean(values)), float(np.std(values, ddof=1)) if len(values) > 1 else None


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--new", type=Path, required=True)
    parser.add_argument("--previous", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--allow-partial", action="store_true")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    rows_by_job, configs, per_seed, proof, coverage, trees, selection = {}, {}, [], [], [], [], []
    complete = {}
    folders = (("previous", args.previous / "matched_20261216", 30),
               ("official", args.new / "main_20261216", 36), ("repeat", args.new / "repeats_20261216", 6),
               ("daily", args.new / "yambda_daily_20261216", 6),
               ("profile", args.new / "ml_selected_20261216", 6))
    roots_by_condition = {}
    for track, folder, count in folders:
        exits = sorted(folder.glob("*.exit.json"))
        if not args.allow_partial:
            assert len(exits) == count and (folder / "exit_code").read_text().strip() == "0", (track, len(exits))
        complete[track] = len(exits)
        for exit_path in exits:
            exit_row = json.loads(exit_path.read_text())
            assert exit_row["exit_code"] == 0, exit_row
            directory = folder / exit_row["job"]
            config, rows, verification = load_job(directory)
            dataset, protocol = config["data"]["dataset"], config["data"]["protocol"]
            condition = f"previous_{dataset}" if track == "previous" else exit_row["condition"] if track in ("official", "daily", "profile") else "YAMBDA_allow_repeats"
            seed = config["arguments"]["seed"]
            key = condition, protocol, seed
            assert key not in rows_by_job
            rows_by_job[key] = rows
            configs[key] = config
            proof.append({"track": track, "condition": condition, **verification})
            groups = defaultdict(list)
            for row in rows:
                groups[row["method"]].append(row)
            for method, group in groups.items():
                per_seed.append({"condition": condition, "dataset": dataset, "protocol": protocol, "seed": seed,
                    "method": method, "n_users": len(group),
                    **{metric: float(np.mean([r[metric] for r in group])) for metric in ("recall", "ndcg")}})
            group = groups["paper_mcts"]
            roots = {r["user"]: r["targets"] for r in group}
            root_key = condition, protocol
            if root_key in roots_by_condition:
                assert roots_by_condition[root_key] == (roots, config["input_manifest_sha256"])
            roots_by_condition[root_key] = roots, config["input_manifest_sha256"]
            if seed == 0:
                n_targets = sum(len(r["targets"]) for r in group)
                coverage.append({"condition": condition, "dataset": dataset, "protocol": protocol,
                    "valid_users": len(config["cohorts"]["valid"]), "test_users": len(group),
                    "eligible_test_users": config["data"]["eligible"]["test"],
                    "positive_events": config["data"]["positive_events"],
                    "catalog_items": config["data"]["n_items"], "candidate_items": config["data"]["candidate_items"],
                    "mean_unique_targets": n_targets / len(group),
                    "target_in_pool_fraction": sum(r["targets_in_pool"] for r in group) / n_targets,
                    "target_seen_fraction": sum(r["targets_seen"] for r in group) / n_targets,
                    "mean_recall_ceiling": float(np.mean([r["reachable_recall_max"] for r in group]))})
            cosine_rows = {r["user"]: r["ranking"] for r in groups["paper_static_cos"]}
            trees.append({"condition": condition, "protocol": protocol, "seed": seed,
                "mean_searched_length": float(np.mean([r["tree"]["searched_length"] for r in group])),
                "mean_tail_length": float(np.mean([r["tree"]["tail_length"] for r in group])),
                "same_order_as_cosine_fraction": float(np.mean([r["ranking"] == cosine_rows[r["user"]] for r in group])),
                "same_set_as_cosine_fraction": float(np.mean([set(r["ranking"]) == set(cosine_rows[r["user"]]) for r in group])),
                "mean_items_shared_with_cosine": float(np.mean([len(set(r["ranking"]) & set(cosine_rows[r["user"]])) for r in group])),
                "mean_recommended_seen": float(np.mean([r.get("recommended_seen", 0) for r in group]))})
            chosen = json.loads((directory / "selection.json").read_text())
            selection.append({"condition": condition, "protocol": protocol, "seed": seed,
                              **chosen["eta"], "c_uct": chosen["c_uct"]})
    if not args.allow_partial:
        conditions = [f"previous_{d}" for d in DATASETS] + ["KuaiRec_small_gt2", "KuaiRec_small_ge08",
            "KuaiRec_big_gt2", "KuaiRec_big_ge08", "VK_UP_official", "VK_IP_official", "YAMBDA_allow_repeats", "ML-1M_validation_selected"]
        expected = {(c, p, s) for c in conditions for p in ("LLN", "GTS") for s in range(3)}
        expected |= {(c, "GTS", s) for c in ("YAMBDA_daily_exclude", "YAMBDA_daily_allow") for s in range(3)}
        assert set(rows_by_job) == expected, "Incomplete or unexpected registered grid"
    aggregate = []
    grouped = defaultdict(list)
    for row in per_seed:
        grouped[row["condition"], row["dataset"], row["protocol"], row["method"]].append(row)
    for (condition, dataset, protocol, method), group in grouped.items():
        if not args.allow_partial:
            assert sorted(r["seed"] for r in group) == [0, 1, 2]
        result = {"condition": condition, "dataset": dataset, "protocol": protocol, "method": method,
                  "n_seeds": len(group), "n_users": group[0]["n_users"]}
        assert len({r["n_users"] for r in group}) == 1
        for metric in ("recall", "ndcg"):
            result[metric], result[metric + "_sd"] = mean_sd([r[metric] for r in group])
        aggregate.append(result)
    index = {(r["condition"], r["protocol"], r["method"]): r for r in aggregate}
    paired = []

    def paired_difference(condition, protocol, method, baseline, baseline_condition=None):
        other = baseline_condition or condition
        keys = [(condition, protocol, seed) for seed in range(3)]
        old_keys = [(other, protocol, seed) for seed in range(3)]
        if not all(key in rows_by_job for key in keys + old_keys):
            return
        users = sorted({r["user"] for r in rows_by_job[keys[0]]})
        a = [{r["user"]: r for r in rows_by_job[key] if r["method"] == method} for key in keys]
        b = [{r["user"]: r for r in rows_by_job[key] if r["method"] == baseline} for key in old_keys]
        for first, second in zip(a, b):
            assert set(first) == set(second) == set(users)
            assert all(first[u]["targets"] == second[u]["targets"] for u in users)
        bootstrap = np.random.default_rng(20261216).integers(len(users), size=(10000, len(users)))
        for metric in ("recall", "ndcg"):
            diff = np.mean([[first[u][metric] - second[u][metric] for u in users] for first, second in zip(a, b)], axis=0)
            lo, hi = np.quantile(diff[bootstrap].mean(axis=1), [.025, .975])
            paired.append({"condition": condition, "protocol": protocol, "method": method,
                "baseline_condition": other, "baseline": baseline, "metric": metric, "n_users": len(users),
                "difference": float(np.mean(diff)), "ci95_low": float(lo), "ci95_high": float(hi),
                "unit": "average three seeds per user, then user bootstrap10000"})

    for condition, protocol in roots_by_condition:
        for method, baseline in (("paper_mcts", "paper_static_cos"), ("paper_mcts", "archive_mcts_blend"),
                                 ("paper_mcts", "paper_static_dot"), ("paper_static_cos", "paper_static_dot"),
                                 ("paper_plan1_pre_cos", "paper_static_dot")):
            paired_difference(condition, protocol, method, baseline)
    for protocol in ("LLN", "GTS"):
        for seed in range(3):
            key = "YAMBDA_allow_repeats", protocol, seed
            if key in configs:
                cfg = configs[key]
                previous = args.previous / "matched_20261216" / f"YAMBDA_{protocol}_seed{seed}"
                assert cfg["reference_manifest_sha256"] == sha(previous / "manifest.json")
                assert cfg["reference_config_sha256"] == sha(previous / "config.json")
                assert cfg["cohorts"] == configs["previous_YAMBDA", protocol, seed]["cohorts"]
        for method in METHODS:
            paired_difference("YAMBDA_allow_repeats", protocol, method, method, "previous_YAMBDA")
    for seed in range(3):
        key = "YAMBDA_daily_allow", "GTS", seed
        if key in configs:
            cfg = configs[key]
            reference = args.new / "yambda_daily_20261216" / f"YAMBDA_daily_exclude_GTS_seed{seed}"
            assert cfg["reference_manifest_sha256"] == sha(reference / "manifest.json")
            assert cfg["reference_config_sha256"] == sha(reference / "config.json")
            assert cfg["cohorts"] == configs["YAMBDA_daily_exclude", "GTS", seed]["cohorts"]
    for method in METHODS:
        paired_difference("YAMBDA_daily_allow", "GTS", method, method, "YAMBDA_daily_exclude")
    for protocol in ("LLN", "GTS"):
        for method in METHODS:
            paired_difference("ML-1M_validation_selected", protocol, method, method, "previous_ML-1M")

    trial_proof, trial_scores = [], []
    grid_root = args.new / "ml_validation_grid_20261216"
    grid_exits = sorted(grid_root.glob("*.exit.json"))
    if not args.allow_partial:
        assert len(grid_exits) == 16 and (grid_root / "exit_code").read_text().strip() == "0"
    for exit_path in grid_exits:
        record = json.loads(exit_path.read_text())
        assert record["exit_code"] == 0
        directory = grid_root / record["job"]
        manifest = json.loads((directory / "manifest.json").read_text())
        n_hashes = 0
        for name, digest in manifest.items():
            if (directory / name).exists():
                assert sha(directory / name) == digest
                n_hashes += 1
            else:
                assert name == "factors.npy"
        cfg = json.loads((directory / "config.json").read_text())
        rows = [json.loads(line) for line in (directory / "valid_rankings.jsonl").read_text().splitlines()]
        assert {r["user"] for r in rows} == set(cfg["valid_users"]) and len(rows) == len(cfg["valid_users"])
        for row in rows:
            rec, targets = row["ranking"], set(row["targets"])
            assert row["method"] == "paper_static_dot" and len(rec) == len(set(rec)) and len(rec) <= 10
            dcg = sum(1 / math.log2(k + 2) for k, item in enumerate(rec) if item in targets)
            idcg = sum(1 / math.log2(k + 2) for k in range(min(10, len(targets))))
            assert abs(row["ndcg"] - dcg / idcg) < 1e-12
            assert abs(row["recall"] - len(set(rec) & targets) / len(targets)) < 1e-12
        average = json.loads((directory / "valid_metrics.json").read_text())["paper_static_dot"]
        for metric in ("recall", "ndcg"):
            assert abs(average[metric] - np.mean([r[metric] for r in rows])) < 1e-12
        trial_scores.append({"job": record["job"], "protocol": cfg["protocol"], **cfg["mf"],
                             "n_users": len(rows), "recall": average["recall"], "ndcg": average["ndcg"]})
        trial_proof.append({"job": record["job"], "rows_checked": len(rows), "hashes_checked": n_hashes})
    chosen_path = grid_root / "selection.json"
    chosen_profiles = {}
    if chosen_path.exists():
        chosen_profiles = json.loads(chosen_path.read_text())
        for protocol, choice in chosen_profiles.items():
            scores = [next(r for r in trial_scores if r["job"] == f"ML-1M_{protocol}_trial{j}")["ndcg"] for j in range(8)]
            assert int(np.argmax(scores)) == choice["trial"]
            assert scores == choice["all_validation_scores"]
            for seed in range(3):
                cfg = configs.get(("ML-1M_validation_selected", protocol, seed))
                if cfg:
                    assert cfg["mf"] == {**choice["mf"], "seed": seed}
                    assert cfg["cohorts"] == configs["previous_ML-1M", protocol, seed]["cohorts"]
                    if seed == 0:
                        trial_manifest = json.loads((grid_root / f"ML-1M_{protocol}_trial{choice['trial']}/manifest.json").read_text())
                        assert cfg["source_factor_sha256"] == trial_manifest["factors.npy"]

    targets = list(csv.DictReader((ROOT / "research/reproduction/paper_targets.csv").open()))
    published = {(r["dataset"], r["protocol"], r["method"]): r for r in targets}
    published_gaps = []
    reference_methods = {"paper_static_dot": "Static-dot", "paper_mcts": "Plan-K-cos",
        **{f"paper_plan1_{timing}_{sim}": f"Plan-1-{sim}" for timing in ("pre", "post") for sim in ("dot", "cos")}}
    for row in aggregate:
        if row["method"] not in reference_methods:
            continue
        reference = published[row["dataset"], row["protocol"], reference_methods[row["method"]]]
        for metric in ("recall", "ndcg"):
            published_gaps.append({"condition": row["condition"], "dataset": row["dataset"],
                "protocol": row["protocol"], "method": row["method"], "metric": metric,
                "n_seeds": row["n_seeds"], "measured": row[metric], "published": float(reference[metric]),
                "difference": row[metric] - float(reference[metric]),
                "comparison_scope": "different action space: allows history items" if "allow" in row["condition"]
                    else "source and unpublished author settings not fully matched"})
    primary = {"ML-1M": "previous_ML-1M", "KuaiRec": "KuaiRec_small_gt2",
               "VK_IP": "VK_IP_official", "VK_UP": "VK_UP_official", "YAMBDA": "previous_YAMBDA"}

    def cell(row, metric):
        if row is None:
            return "—"
        sd = row[metric + "_sd"]
        value = f"{float(row[metric]):.4f} ± {float(sd):.4f}" if sd is not None else f"{row[metric]:.4f} (1 seed)"
        return value + (f" ({row['n_seeds']} seeds)" if row.get("n_seeds", 3) == 2 else "")

    tables = ["# Официальные источники: сравнение с опубликованными числами", "",
        "Наши числа — среднее ± SD по трём seed. ML-1M и YAMBDA без повторов перенесены из прошлой серии без переобучения.",
        "KuaiRec: small, watch_ratio>2, миллисекунды; VK: готовые официальные срезы целиком.",
        "Точные авторские срезы и настройки всё ещё не установлены; приведённые значения статьи — ориентиры.", ""]
    if args.allow_partial:
        tables += ["**Промежуточные неполные результаты.**", ""]
    main_methods = ("archive_static_dot", "archive_greedy_dot", "archive_mcts_blend", "paper_static_dot", "paper_static_cos", "paper_plan1_pre_cos", "paper_mcts")
    for protocol in ("LLN", "GTS"):
        for metric in ("recall", "ndcg"):
            tables += [f"## {protocol}: {metric}@10", "", "| Источник и метод | ML-1M | KuaiRec | VK_IP (запуски: official) | VK_UP (запуски: official) | YAMBDA 50M |",
                       "|---|---:|---:|---:|---:|---:|"]
            for method in ("Static-dot", "Plan-1-cos", "Plan-K-cos", *main_methods):
                values = [cell(published.get((dataset, protocol, method)) if method in PUBLISHED else
                               index.get((primary[dataset], protocol, method)), metric) for dataset in DATASETS]
                tables.append("| " + " | ".join([PUBLISHED.get(method, LABELS.get(method)), *values]) + " |")
            tables.append("")
    tables += ["## KuaiRec: все заранее заданные варианты", "",
        "| Матрица и порог | Протокол | Static-dot Recall | Static-dot nDCG | MCTS по статье Recall | MCTS по статье nDCG |",
        "|---|---|---:|---:|---:|---:|"]
    for condition in ("previous_KuaiRec", "KuaiRec_small_ge08", "KuaiRec_small_gt2", "KuaiRec_big_ge08", "KuaiRec_big_gt2"):
        label = {"previous_KuaiRec": "Малая, ≥0.8, до секунды (прошлая серия)",
                 "KuaiRec_small_ge08": "Малая, ≥0.8, миллисекунды", "KuaiRec_small_gt2": "Малая, >2, миллисекунды",
                 "KuaiRec_big_ge08": "Большая, ≥0.8, миллисекунды", "KuaiRec_big_gt2": "Большая, >2, миллисекунды"}[condition]
        for protocol in ("LLN", "GTS"):
            values = [cell(index.get((condition, protocol, method)), metric) for method in ("paper_static_dot", "paper_mcts") for metric in ("recall", "ndcg")]
            tables.append("| " + " | ".join([label, protocol, *values]) + " |")
    tables += ["", "## YAMBDA: временные границы и повторные треки", "",
        "В каждой паре «повторы запрещены/разрешены» совпадают факторы, пользователи и целевые объекты. Между разными разбиениями они различаются.",
        "Разрешение треков из истории соответствует отдельному бенчмарку YAMBDA, но противоречит доступным действиям статьи (§2.1: только unconsumed items). Это диагностика другого протокола, не воспроизведение статьи.", "",
        "| Политика | Протокол | Метод | Recall@10 | nDCG@10 |", "|---|---|---|---:|---:|"]
    for protocol in ("LLN", "GTS"):
        conditions = [("previous_YAMBDA", "Исходное разбиение, повторы запрещены"),
                      ("YAMBDA_allow_repeats", "Исходное разбиение, повторы разрешены")]
        if protocol == "GTS":
            conditions += [("YAMBDA_daily_exclude", "Официальные суточные границы, повторы запрещены"),
                           ("YAMBDA_daily_allow", "Официальные суточные границы, повторы разрешены")]
        for condition, label in conditions:
            for method in ("paper_static_dot", "paper_static_cos", "paper_plan1_pre_cos", "paper_mcts"):
                row = index.get((condition, protocol, method))
                tables.append("| " + " | ".join([label, protocol, LABELS[method], cell(row, "recall"), cell(row, "ndcg")]) + " |")
    tables += ["", "## Plan-1: dot/cosine и момент оценки сходства", "",
        "«До» — сходство исходного профиля с кандидатом, как в формуле награды. «После» — сходство после воображаемого добавления кандидата, как в текстовом описании Plan-1. Бонус устойчивости одинакового вида; его вес выбирается на валидации отдельно для каждого варианта.",
        "Данные совпадают с четырьмя основными таблицами выше. Пара в ячейке: Recall@10 / nDCG@10; полные SD сохранены в aggregate.csv.", "",
        "| Датасет | Протокол | Статья: Plan-1 dot | Наш: dot до | Наш: dot после | Статья: Plan-1 cos | Наш: cos до | Наш: cos после |",
        "|---|---|---:|---:|---:|---:|---:|---:|"]

    def pair(row):
        return "—" if row is None else f"{float(row['recall']):.4f} / {float(row['ndcg']):.4f}"

    for protocol in ("LLN", "GTS"):
        for dataset in DATASETS:
            values = [pair(published[dataset, protocol, "Plan-1-dot"])]
            values += [pair(index.get((primary[dataset], protocol, f"paper_plan1_{timing}_dot"))) for timing in ("pre", "post")]
            values += [pair(published[dataset, protocol, "Plan-1-cos"])]
            values += [pair(index.get((primary[dataset], protocol, f"paper_plan1_{timing}_cos"))) for timing in ("pre", "post")]
            tables.append("| " + " | ".join([dataset, protocol, *values]) + " |")
    tables += ["", "## ML-1M: параметры iALS выбраны на валидации", "",
        "| Настройка | Протокол | Метод | Recall@10 | nDCG@10 |", "|---|---|---|---:|---:|"]
    for protocol in ("LLN", "GTS"):
        for condition, label in (("previous_ML-1M", "Прежние параметры архива"), ("ML-1M_validation_selected", "Выбор по валидации")):
            for method in ("archive_static_dot", "archive_mcts_blend", "paper_static_dot", "paper_static_cos", "paper_plan1_pre_cos", "paper_mcts"):
                row = index.get((condition, protocol, method))
                tables.append("| " + " | ".join([label, protocol, LABELS[method], cell(row, "recall"), cell(row, "ndcg")]) + " |")
    tables += ["", "## Что возвращает дерево по сравнению с обычным cosine", "",
        "Средние по пользователям и seed. Глубина поиска — число позиций, взятых из построенного дерева. Если их меньше десяти, оставшийся хвост достраивается жадно; это явно выбранная нами обработка короткого пути.", "",
        "| Условие | Протокол | Позиций из дерева | Общих объектов из 10 | Совпадает весь набор | Совпадает и порядок |",
        "|---|---|---:|---:|---:|---:|"]
    diagnostic_conditions = [(condition, dataset) for dataset, condition in primary.items()]
    diagnostic_conditions += [("ML-1M_validation_selected", "ML-1M, выбор iALS на валидации")]
    for condition, label in diagnostic_conditions:
        for protocol in ("LLN", "GTS"):
            group = [r for r in trees if r["condition"] == condition and r["protocol"] == protocol]
            values = ["—"] * 4 if not group else [
                f"{np.mean([r['mean_searched_length'] for r in group]):.2f}",
                f"{np.mean([r['mean_items_shared_with_cosine'] for r in group]):.2f}",
                f"{100 * np.mean([r['same_set_as_cosine_fraction'] for r in group]):.1f}%",
                f"{100 * np.mean([r['same_order_as_cosine_fraction'] for r in group]):.1f}%"]
            tables.append("| " + " | ".join([label, protocol, *values]) + " |")
    (args.output / "tables_ru.md").write_text("\n".join(tables) + "\n")
    for filename, rows in (("per_seed.csv", per_seed), ("aggregate.csv", aggregate), ("coverage.csv", coverage),
                           ("paired_differences.csv", paired), ("tree_diagnostics.csv", trees),
                           ("selected_parameters.csv", selection), ("artifact_verification.csv", proof),
                           ("ml_validation_scores.csv", trial_scores), ("ml_trial_verification.csv", trial_proof),
                           ("published_gaps.csv", published_gaps)):
        write_csv(args.output / filename, rows)
    write_json(args.output / "summary_verification.json", {
        "complete": not args.allow_partial, "completed_jobs": complete,
        "ranking_rows_recomputed": sum(r["rows_checked"] for r in proof),
        "new_ranking_rows_recomputed": sum(r["rows_checked"] for r in proof if r["track"] != "previous"),
        "downloaded_hashes_checked": sum(r["downloaded_hashes_checked"] for r in proof),
        "validation_grid_trials": len(trial_scores),
        "validation_grid_rows_recomputed": sum(r["rows_checked"] for r in trial_proof),
        "validation_grid_hashes_checked": sum(r["hashes_checked"] for r in trial_proof),
        "aggregator_sha256": sha(__file__), "repeat_inputs_verified_against_reference": True})
    write_json(args.output / "ml_selected_profiles.json", chosen_profiles)
    write_json(args.output / "dataset_metadata.json", {f"{condition}/{protocol}": cfg["data"]
        for (condition, protocol, seed), cfg in configs.items() if seed == 0})
    print(json.dumps(json.loads((args.output / "summary_verification.json").read_text()), indent=2))


if __name__ == "__main__":
    main()
