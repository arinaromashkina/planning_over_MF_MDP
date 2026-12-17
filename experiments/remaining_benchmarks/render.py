"""Generate complete Russian benchmark tables from independently verified CSVs."""
import argparse
import csv
import json
from pathlib import Path

NAMES = {
    "popularity": "Популярность",
    "static_dot": "Обычный dot",
    "static_cos": "Обычный cosine",
    "item_norm": "Длина вектора объекта",
    "leverage_only": "Только vᵀPv",
    "pool_norm": "Длина вектора внутри пула поиска",
    "pool_popularity": "Популярность внутри пула поиска",
    "pool_cosine": "Cosine внутри пула поиска",
    "plan1_unit": "Plan-1: единичная прибавка",
    "plan1_matched": "Plan-1: вес как при обучении",
    "greedy": "Жадная последовательность",
    "beam": "Beam: поиск нескольких путей",
    "mcts": "MCTS: поиск по дереву",
    "selected_tree": "Дерево, выбранное на валидации",
    "greedy_tree_width": "Жадный выбор с шириной дерева",
}


def rows(root, name):
    with (root / (name + ".csv")).open() as handle:
        return list(csv.DictReader(handle))


def tree_description(selection):
    method = next(m for m in selection["methods"] if m["name"] == "selected_tree")
    settings = method["settings"]
    if method["family"] == "mcts":
        return f"MCTS, {settings['simulations']} симуляций, {settings['width']} ветвей на узел"
    return f"Beam, {settings['beam_width']} сохраняемых путей, {settings['width']} продолжений на путь"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--report", type=Path, required=True)
    args = parser.parse_args()
    root = args.report
    proof = json.loads((root / "verification.json").read_text())
    assert not proof["partial"]
    aggregate, paired = rows(root, "aggregate"), rows(root, "paired")
    selections = json.loads((root / "selections.json").read_text())
    mf = {r["condition"]: r for r in rows(root, "mf_choices")}
    conditions = list(selections)
    text = [
        "# YAMBDA и VK: полное сравнение бейзлайнов и планирования", "",
        "Проверяем простую гипотезу: если заранее проиграть несколько будущих рекомендаций, "
        "удастся ли лучше расположить действительно интересные пользователю объекты в первой десятке?", "",
        "Обучаем только iALS на прошлых взаимодействиях. Все методы в одной строке эксперимента получают "
        "одни и те же векторы объектов и историю пользователя. Планировщики не обучаются: они "
        "перебирают возможные продолжения, считая каждую воображаемую рекомендацию принятой.", "",
        "**nDCG@10** учитывает и попадание в интересы пользователя, и место попадания: ближе к началу лучше. "
        "**Recall@10** показывает долю найденных объектов из отложенных интересов. Выше — лучше для обеих метрик. "
        "Улучшение только nDCG может означать перестановку тех же объектов, а не новые попадания.", "",
        "**LLN:** у каждого пользователя последние пять событий — тест, предыдущие пять — валидация. "
        "**GTS:** общие временные границы между обучением, валидацией и тестом; "
        "для VK используются официальные недельные индексы. В тестовую историю добавлена валидационная история; "
        "векторы объектов обучены только на train.", "",
        "## Что означают методы", "",
        "| Метод | Как получается десятка рекомендаций |",
        "|---|---|",
        "| Популярность | Самые частые объекты в обучающих данных. |",
        "| Обычный dot / cosine | Сходство вектора пользователя с векторами объектов, без воображаемых переходов. |",
        "| Длина вектора | Сортировка по ‖v‖, без направления вектора пользователя и без планирования. |",
        "| Только vᵀPv | Сортировка по неопределённости оценки объекта в текущей истории. |",
        "| Контроли внутри пула | Те же простые правила, но только на кандидатах, доступных дереву. |",
        "| Plan-1 | Каждый объект отдельно добавляем в историю как положительный и оцениваем его новым dot. Берём десять лучших. |",
        "| Жадная последовательность | Выбираем лучший объект, добавляем в воображаемую историю и повторяем десять раз. |",
        "| Beam | Сохраняем несколько перспективных последовательностей и выбираем путь с наибольшей суммой наград. |",
        "| MCTS | Исследуем дерево последовательностей; каждую пробу дополняем жадно до десяти шагов. |", "",
        "Plan-1 с единичной прибавкой использует переход статьи. В согласованном варианте и в поиске "
        "вес первого положительного сигнала равен весу при обучении: "
        "ΔA = αvvᵀ, Δb = (1 + α)v. Награда поиска — dot после перехода; γ = 0.95, η = 0. "
        "Это продолжение исследования, с изменённой наградой и переходом относительно основной конфигурации статьи.", "",
        "## Полные результаты", "",
        "На условие: 1000 пользователей валидации, 2000 теста, три инициализации iALS. "
        "Тестовые пользователи одинаковы у всех методов и инициализаций. "
        "Числа — среднее ± SD между инициализациями, в долях; SD не является доверительным интервалом. "
        "Обучение использует полный подготовленный каталог; выдача ограничена 5000 популярными train-объектами. "
        "Уже просмотренные объекты исключены из выдачи. Все отложенные объекты остаются в знаменателе.", "",
    ]
    for condition in conditions:
        group = {r["method"]: r for r in aggregate if r["condition"] == condition}
        selection, fit = selections[condition], mf[condition]
        text += [
            "### " + condition.replace("_", " "), "",
            f"Выбрано на валидации: iALS d={fit['factors']}, α={fit['alpha']}, λ={fit['reg']}, "
            f"{fit['epoch']} эпох. Лучший статический метод: **{NAMES[selection['best_static']]}**. "
            f"Выбранное дерево: **{tree_description(selection)}**.", "",
            "| Метод | Recall@10 | nDCG@10 |", "|---|---:|---:|",
        ]
        for method, name in NAMES.items():
            row = group[method]
            cells = [f"{float(row[m]):.5f} ± {float(row[m + '_sd']):.5f}" for m in ("recall", "ndcg")]
            text.append(f"| {name} | {' | '.join(cells)} |")
        text += ["", "Строка выбранного дерева повторяет строку Beam или MCTS; это один запуск, а не ещё одна модель. "
                 "Пул поиска — объединение top-50 dot и top-50 согласованного Plan-1, максимум 100 объектов.", ""]
    text += ["## Основные парные сравнения", "",
        "У каждого пользователя сначала усредняем три инициализации, затем строим 95% интервалы "
        "по 10 000 парных bootstrap-выборок пользователей. Интервал целиком выше нуля поддерживает выигрыш "
        "в этом условии. Исследовательские интервалы без поправки на множественные сравнения.", "",
        "| Условие | Выбранное дерево минус | Δ Recall@10 [95% ДИ] | Δ nDCG@10 [95% ДИ] |",
        "|---|---|---:|---:|"]
    for condition in conditions:
        for baseline in dict.fromkeys(("greedy", "plan1_matched", selections[condition]["best_static"])):
            cells = []
            for metric in ("recall", "ndcg"):
                r = next(r for r in paired if (r["condition"], r["method"], r["baseline"], r["metric"]) ==
                         (condition, "selected_tree", baseline, metric))
                cells.append(f"{float(r['difference']):+.5f} [{float(r['ci95_low']):+.5f}; {float(r['ci95_high']):+.5f}]")
            text.append(f"| {condition} | {NAMES[baseline]} | {' | '.join(cells)} |")
    text += ["", "## Ограничения достижимого результата", "",
        "Даже идеальная сортировка не найдёт целевые объекты, которых нет в разрешённой выдаче. "
        "Первые три доли ниже считаются по парам пользователь–целевой объект; последняя — средний "
        "достижимый Recall@10 по пользователям. Покрытие пула поиска усреднено по трём инициализациям.", "",
        "| Условие | Цели уже в истории | Цели доступны в top-5000 | Цели доступны поиску | Потолок Recall@10 |",
        "|---|---:|---:|---:|---:|"]
    cov = rows(root, "coverage")
    for condition in conditions:
        group = [r for r in cov if r["condition"] == condition]
        cells = [f"{100*sum(float(r[key]) for r in group)/len(group):.2f}%" for key in
                 ("seen_pair_fraction", "available_pair_fraction", "search_pair_fraction", "mean_recall_ceiling")]
        text.append(f"| {condition} | {' | '.join(cells)} |")
    text += ["", "Полные численные данные: [aggregate.csv](aggregate.csv), [paired.csv](paired.csv), "
        "[curves.csv](curves.csv), [tree_diagnostics.csv](tree_diagnostics.csv). "
        "Источники и границы применимости: [протокол](PROTOCOL.md), [инструкция запуска](README.md).", ""]
    (root / "tables_ru.md").write_text("\n".join(text))
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=(12, 5), constrained_layout=True)
    for axis, metric, title in zip(axes, ("recall", "ndcg"), ("Recall@10", "nDCG@10")):
        for offset, baseline, color, label in (
                (-.19, "greedy", "#2166ac", "Tree minus greedy"),
                (0., "plan1_matched", "#7570b3", "Tree minus Plan-1"),
                (.19, "best_static", "#b2182b", "Tree minus validation-best static")):
            for i, condition in enumerate(conditions):
                second = selections[condition]["best_static"] if baseline == "best_static" else baseline
                r = next(r for r in paired if (r["condition"], r["method"], r["baseline"], r["metric"]) ==
                         (condition, "selected_tree", second, metric))
                mean, low, high = [float(r[k]) for k in ("difference", "ci95_low", "ci95_high")]
                axis.errorbar(mean, i + offset, xerr=[[max(0, mean-low)], [max(0, high-mean)]],
                              fmt="o", color=color, capsize=3, label=label if i == 0 else None)
        axis.set_yticks(range(len(conditions)), conditions)
        axis.invert_yaxis()
        axis.axvline(0, color="#555555", linewidth=1)
        axis.set_title(title)
        axis.set_xlabel("Paired difference (95% interval)")
        axis.grid(axis="x", alpha=.2)
        axis.legend(fontsize=8, loc="best")
    for ext in ("pdf", "png"):
        fig.savefig(root / ("paired_effects." + ext), dpi=170)
    plt.close(fig)


if __name__ == "__main__":
    main()
