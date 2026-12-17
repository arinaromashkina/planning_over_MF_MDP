"""Render aggregate-only tables and standalone learning-curve figures."""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path


NAMES = {
    "old_static_dot": "Обычный dot, прежние настройки",
    "old_static_cos": "Обычный cosine, прежние настройки",
    "popularity": "Популярность",
    "static_dot": "Обычный dot, выбранные настройки",
    "static_cos": "Обычный cosine, те же векторы",
    "legacy_mcts": "Прежний MCTS, те же векторы",
    "plan1": "Plan-1: независимый один шаг",
    "greedy": "Последовательный жадный выбор",
    "beam": "Поиск нескольких путей (beam)",
    "mcts": "MCTS с полным продолжением пути",
    "selected_tree": "Дерево, выбранное на валидации",
    "greedy_tree_reward": "Жадный выбор с наградой выбранного дерева",
}
CONDITIONS = [(d, p) for d in ("ML-1M", "KuaiRec") for p in ("LLN", "GTS")]


def read_csv(root, name):
    with (root / name).open() as f:
        return list(csv.DictReader(f))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--report", type=Path, required=True)
    args = parser.parse_args()
    root = args.report
    proof = json.loads((root / "verification.json").read_text())
    assert not proof["partial"], "Only complete verified results belong in final tables"
    aggregate = {(r["dataset"], r["protocol"], r["method"]): r for r in read_csv(root, "aggregate.csv")}
    selected = json.loads((root / "selections.json").read_text())
    learning = read_csv(root, "iteration_effect.csv")
    paired = read_csv(root, "paired.csv")
    lines = ["# Сильный iALS и проверка пользы планирования", "",
        "Все значения — тестовые Recall@10 / nDCG@10, если не написано «валидация». "
        "Среднее ± выборочное SD по трём инициализациям обучения, на одних и тех же 200 пользователях. "
        "SD не является доверительным интервалом. Метрики приведены в долях, без умножения на 100.", "",
        "LLN: последние пять событий — тест, предыдущие пять — валидация. "
        "GTS: общее временное разбиение; тест содержит поздние события. "
        "Повторные рекомендации из истории запрещены, но все уникальные целевые объекты входят в знаменатель.", ""]
    for dataset, protocol in CONDITIONS:
        lines += [f"## {dataset}, {protocol}", "", "| Метод | Recall@10 | nDCG@10 |", "|---|---:|---:|"]
        for method, name in NAMES.items():
            r = aggregate[dataset, protocol, method]
            cells = [f"{float(r[m]):.5f} ± {float(r[m+'_sd']):.5f}" for m in ("recall", "ndcg")]
            lines.append(f"| {name} | {' | '.join(cells)} |")
        s = selected[f"{dataset}/{protocol}"]
        m = s["mf"]
        lines += ["", f"На валидации выбраны: d={m['mf']['factors']}, α={m['mf']['alpha']:g}, "
            f"λ={m['mf']['reg']:g}, {m['epoch']} итераций. "
            f"Лучший статический метод на валидации: {NAMES[s['best_static_name']]}. "
            f"Выбранное дерево: `{s['selected_tree_name']}`. "
            "Строка выбранного дерева повторяет beam или MCTS; это заранее выбранный вариант, а не новый метод.", ""]
    lines += ["## Что изменили дополнительные итерации", "",
        "Исходные d=48, α=40, λ=0,1, seed=0. В таблице — nDCG@10 обычного dot на валидации. "
        "Это контроль числа итераций, без смены других параметров.", "",
        "| Датасет | Протокол | 10 итераций | 80 итераций | Лучшее число итераций |",
        "|---|---|---:|---:|---:|"]
    for r in sorted(learning, key=lambda x: (x['dataset'], x['protocol'])):
        lines.append(f"| {r['dataset']} | {r['protocol']} | {float(r['ndcg10']):.5f} | {float(r['ndcg80']):.5f} | {r['best_epoch']} |")
    lines += ["", "## Парные разности на одних пользователях", "",
        "Сначала усредняем три seed каждого пользователя, затем делаем 10 000 парных bootstrap-выборок "
        "пользователей. Интервал 95%, без поправки на множественные сравнения. "
        "Положительная разность означает преимущество первого метода. "
        "Это исследовательская оценка: тестовые периоды уже изучались в предыдущих сериях.", "",
        "| Датасет / протокол | Первый метод − бейзлайн | Метрика | Разность | 95% интервал |",
        "|---|---|---|---:|---:|"]
    for r in paired:
        lines.append(f"| {r['dataset']} / {r['protocol']} | {NAMES[r['method']]} − {NAMES[r['baseline']]} | "
            f"{r['metric']} | {float(r['difference']):+.5f} | [{float(r['ci95_low']):+.5f}; {float(r['ci95_high']):+.5f}] |")
    lines += ["", "## Какие переходы выбрала валидация", "",
        "«Единичный» — прибавить одно положительное взаимодействие по формуле статьи. "
        "«С весом обучения» — заменить неизвестный объект его первым положительным взаимодействием "
        "с тем же confidence, что использовался при обучении iALS. Это два разных допущения.", "",
        "| Датасет / протокол | Метод | Переход | Сходство | Вес бонуса η | Момент оценки | Настройки поиска |",
        "|---|---|---|---|---:|---|---|"]
    for dataset, protocol in CONDITIONS:
        for m in selected[f"{dataset}/{protocol}"]["methods"]:
            if "reward" not in m: continue
            r = m['reward']
            lines.append(f"| {dataset} / {protocol} | {NAMES[m['name']]} | "
                f"{'Единичный' if r['transition']=='unit' else 'С весом обучения'} | {r['sim']} | {r['eta']:g} | "
                f"{'До перехода' if r['timing']=='pre' else 'После перехода'} | "
                f"{json.dumps(m.get('settings', {}), sort_keys=True)} |")
    lines += ["", "Пустые настройки означают: горизонт 10, ширина 20, γ=0,95. "
        "Для MCTS γ=0,95 и горизонт 10; остальные параметры указаны явно. "
        "Бонус η/(1+|изменение dot|) поощряет небольшое изменение собственной оценки объекта.", ""]
    (root / "tables_ru.md").write_text("\n".join(lines))

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    curves = read_csv(root, "curves.csv")
    datasets = ["ML-1M", "KuaiRec", "YAMBDA", "VK_UP", "VK_IP"]
    fig, axes = plt.subplots(5, 2, figsize=(11, 14), constrained_layout=True)
    for i, dataset in enumerate(datasets):
        for j, protocol in enumerate(("LLN", "GTS")):
            ax = axes[i, j]
            for method, color in (("static_dot", "#2459a6"), ("static_cos", "#e17c05"), ("popularity", "#777777")):
                rows = sorted([r for r in curves if (r['dataset'], r['protocol'], r['profile'], r['method']) ==
                    (dataset, protocol, '0', method)], key=lambda r: int(r['epoch']))
                ax.plot([int(r['epoch']) for r in rows], [float(r['ndcg']) for r in rows],
                        marker='o', label=method, color=color, linewidth=1.6)
            ax.set_title(f"{dataset} / {protocol}")
            ax.set_xscale('log', base=2)
            ax.set_xticks([1, 5, 10, 20, 40, 80], ['1', '5', '10', '20', '40', '80'])
            ax.set_xlabel('ALS iterations')
            ax.set_ylabel('Validation nDCG@10')
            ax.grid(alpha=.2)
            if i == 0 and j == 0: ax.legend(fontsize=8)
    fig.suptitle('Fixed original MF profile: d=48, alpha=40, lambda=0.1, seed=0', fontsize=13)
    for ext in ('png', 'pdf'):
        fig.savefig(root / f"learning_curves.{ext}", dpi=170)
    plt.close(fig)


if __name__ == "__main__":
    main()
