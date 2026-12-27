"""Readable Russian tables with separate full and matched-search cohorts."""
import argparse
import csv
import json
from pathlib import Path

VARIANTS = {
    "A0":"Состояние архива: ALS по всем событиям",
    "C0":"ALS по уникальным объектам",
    "C1":"iALS: постоянный вес",
    "C2":"iALS: единичная прибавка",
    "C3-bin":"iALS: сильный сигнал без повторов",
    "C3":"Стандартный iALS с повторами",
    "C4":"iALS с силой взаимодействия",
    "paper_unit":"Состояние iALS + переход статьи",
}
SHORT = {"A0":"Архив", "C0":"ALS", "C1":"Постоянный вес", "C2":"+1",
         "C3-bin":"iALS без повторов", "C3":"iALS", "C4":"iALS + сила",
         "paper_unit":"Переход статьи"}
POLICIES = {"dot":"Обычный dot", "cos":"Обычный cosine", "plan1":"Один воображаемый шаг",
            "plan1_cos":"Один шаг, без штрафа", "plan1_dot":"Один шаг с dot",
            "plan1_pre":"Оценка до перехода", "greedy":"Жадная последовательность",
            "mcts":"Дерево MCTS", "mcts_pre":"MCTS с оценкой до перехода"}


def read_csv(root, name):
    with (root/(name+".csv")).open() as handle:
        return list(csv.DictReader(handle))


def description(name):
    if name in ("popularity", "pool_popularity"):
        return "Популярность"
    if name in ("item_norm", "pool_item_norm"):
        return "Длина вектора объекта"
    _, variant, _, policy = name.split(":")
    return POLICIES.get(policy, policy)+" ("+SHORT[variant]+")"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--report", type=Path, required=True)
    args = parser.parse_args()
    root = args.report
    proof = json.loads((root/"verification.json").read_text())
    assert not proof["partial"]
    selections = json.loads((root/"selections.json").read_text())
    conditions = list(selections)
    aggregate = {(r["condition"], r["cohort"], r["method"]):r for r in read_csv(root, "aggregate")}
    pairs = {(r["condition"], r["cohort"], r["method"], r["baseline"], r["metric"]):r
             for r in read_csv(root, "paired")}
    paper = {(r["condition"], r["method"]):r for r in read_csv(root, "paper_reference")}
    similarity_paper = {(r["condition"],r["similarity"]):r
                        for r in read_csv(root,"paper_similarity_reference")}
    mf = {r["condition"]:r for r in read_csv(root, "mf_choices")}
    def cell(condition, method, metric, scope="full", sd=True):
        row = aggregate[condition, scope, method]
        value = f"{float(row[metric]):.5f}"
        if sd:
            value += f" ± {float(row[metric+'_sd']):.5f}"
        return value
    def effect(condition, method, base, metric="ndcg", scope="search"):
        row = pairs[condition, scope, method, base, metric]
        return (f"{float(row['difference']):+.6f} "
                f"[{float(row['ci95_low']):+.6f}; {float(row['ci95_high']):+.6f}]")
    intro = [
        "# Старое ALS-состояние и новые формулы iALS", "",
        "Проверяем две вещи: **помогает ли правильнее учитывать историю пользователя** "
        "и **даёт ли поиск будущих рекомендаций выигрыш поверх обычного сходства**. "
        "Дополнительно пробуем приблизиться к результатам arXiv:2607.02115v2.", "",
        "В архиве факторы объектов уже обучаются через iALS. Отличие — в расчёте пользователя: "
        "архив берёт только положительную историю, а iALS учитывает и отсутствие взаимодействий "
        "со всем каталогом. В этой серии новые факторы не обучались: использованы ранее "
        "проверенные, выбранные на validation факторы. Внутри каждого сравнения они одинаковы.", "",
        "Под «переходом» понимаем пересчёт вектора пользователя и его матрицы неопределённости "
        "после **воображаемого положительного взаимодействия** с выбранным объектом. "
        "Новых настоящих ответов пользователя планировщик не получает.", "",
        "## Что означают варианты", "",
        "| Вариант | Как учитывается история | Что происходит при воображаемом первом взаимодействии |",
        "|---|---|---|",
        "| Архив, A0 | Каждое событие имеет вес 1; повторы суммируются. Непросмотренные объекты не входят в состояние. | Добавляем наблюдение веса 1. |",
        "| ALS по истории, C0 | Каждый уникальный просмотренный объект имеет вес 1. | Добавляем наблюдение веса 1. |",
        "| Постоянный iALS, C1 | Все объекты имеют вес 1, просмотренные и непросмотренные. | Меняем интерес с 0 на 1; вес не меняется. |",
        "| iALS с прибавкой 1, C2 | Вес непросмотренного 1, просмотренного 2. | Меняем интерес на 1 и вес с 1 на 2. |",
        "| iALS без повторов, C3-bin | Вес просмотренного 1+α; число повторов не учитываем. | Меняем вес с 1 на 1+α. |",
        "| Стандартный iALS, C3 | Вес 1+α×число взаимодействий. | Меняем интерес на 1 и вес с 1 на 1+α. |",
        "| Взвешенный iALS, C4 | Вместо числа событий — сумма их силы. | Сила нового воображаемого события равна средней train-силе. |",
        "| Переход статьи, paper_unit | Начальное состояние такое же, как C3. | Добавляем отдельное наблюдение веса 1; это отличается от замены веса в C3. |", "",
        "Сила: rating/5 в MovieLens, доля прослушивания/просмотра с ограничением [0,1] в остальных данных. "
        "Нормировка — только по среднему train. В KuaiRec положительные события имеют watch_ratio>2, "
        "поэтому после ограничения сила всегда 1: C4 и C3 здесь совпадают по определению.", "",
        "## Как получаем рекомендации", "",
        "| Метод | Что делает |",
        "|---|---|",
        "| Популярность | Берёт самые частые объекты в train. |",
        "| Обычный dot | Сортирует по скалярному произведению пользователя и объекта. |",
        "| Обычный cosine | Сортирует по углу между векторами, убирая влияние их длины. |",
        "| Длина вектора | Сортирует по ‖v‖; контроль без направления интересов пользователя. |",
        "| Один шаг, Plan-1 | Каждый объект отдельно добавляет как положительный и оценивает cosine после этого. Выбирает десять лучших. |",
        "| Жадная последовательность | Выбирает один объект, обновляет воображаемую историю и повторяет выбор десять раз. |",
        "| Дерево MCTS, Plan-K | Сравнивает несколько продолжений и выбирает последовательность с большой суммарной наградой. |", "",
        "К cosine после перехода добавляется 0.1/(1+|изменение dot|). "
        "Это поощряет небольшой сдвиг оценки. У жадного выбора и дерева одинаковые награда и переход. "
        "MCTS: 256 симуляций, 5 продолжений в узле, горизонт 10, γ=0.95.", "",
        "**Метрики:** Recall@10 — доля найденных целевых объектов; nDCG@10 дополнительно учитывает "
        "порядок, отдавая больший вес первым местам. Выше — лучше. "
        "Далее среднее ± SD по трём инициализациям; SD не является доверительным интервалом.", "",
        "**LLN:** последние пять событий — тест, предыдущие пять — validation. "
        "**GTS:** единые временные границы train/validation/test. В тесте история включает validation, "
        "а факторы обучены только на train. Все отложенные объекты остаются в знаменателе, "
        "включая недоступные и уже просмотренные. Для VK время задано номером официальной недели "
        "и порядком строк внутри файла: точных времён событий в этих исходниках нет.", "",
    ]
    text = intro + [
        "## 1. Бейзлайны и один шаг на полной тестовой группе", "",
        "Здесь доступны все разрешённые кандидаты: родной каталог для ML-1M/KuaiRec и top-5000 train "
        "для YAMBDA/VK, за вычетом истории. Матрица iALS при этом использует полный каталог. "
        "Параметры факторов, α и λ фиксированы. Эта таблица сравнивает именно формулы.", ""]
    for condition in conditions:
        fit = mf[condition]
        n = aggregate[condition, "full", "fixed:C3:full:dot"]["n_users"]
        text += [f"### {condition.replace('_', ' ')}: {n} пользователей", "",
                 f"Факторы: d={fit['factors']}, α={fit['alpha']}, λ={fit['reg']}, {fit['epoch']} эпох.", "",
                 "| Бейзлайн | Recall@10 | nDCG@10 |", "|---|---:|---:|"]
        for method in ("popularity", "item_norm"):
            text.append(f"| {description(method)} | {cell(condition,method,'recall')} | {cell(condition,method,'ndcg')} |")
        text += ["", "| Вариант | dot Recall | dot nDCG | cosine Recall | cosine nDCG | Plan-1 Recall | Plan-1 nDCG |",
                 "|---|---:|---:|---:|---:|---:|---:|"]
        for variant, name in VARIANTS.items():
            cells = [cell(condition, f"fixed:{variant}:full:{m}", metric)
                     for m in ("dot", "cos", "plan1") for metric in ("recall", "ndcg")]
            text.append(f"| {name} | {' | '.join(cells)} |")
        text += [""]
    text += ["## 2. Даёт ли дерево больше, чем один шаг и жадный выбор?", "",
        "Отдельная вложенная группа из 500 пользователей. **Все четыре столбца ниже используют "
        "одних пользователей и один набор кандидатов**: объединение top-50 dot, cosine и Plan-1 "
        "стандартного iALS, максимум 150 объектов. Этот пул фиксируется до поиска. "
        "Числа из раздела 1 нельзя напрямую вычитать из чисел этого раздела.", ""]
    for condition in conditions:
        text += [f"### {condition.replace('_', ' ')}", "",
            "| Вариант | cosine Recall | cosine nDCG | Plan-1 Recall | Plan-1 nDCG | Жадный Recall | Жадный nDCG | MCTS Recall | MCTS nDCG |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
        for variant, name in VARIANTS.items():
            cells = [cell(condition, f"fixed:{variant}:pool:{m}", metric, "search")
                     for m in ("cos", "plan1", "greedy", "mcts") for metric in ("recall", "ndcg")]
            text.append(f"| {name} | {' | '.join(cells)} |")
        text += ["", "| Простой контроль в том же пуле | Recall@10 | nDCG@10 |", "|---|---:|---:|"]
        for method in ("pool_popularity", "pool_item_norm"):
            text.append(f"| {description(method)} | {cell(condition,method,'recall','search')} | {cell(condition,method,'ndcg','search')} |")
        text += [""]
    text += ["## 3. Проверка выигрыша стандартного iALS с деревом", "",
        "95% парные интервалы: сначала усредняем три инициализации для каждого пользователя, "
        "затем 10 000 bootstrap-выборок пользователей. Интервал целиком выше нуля поддерживает "
        "выигрыш в этом условии. Это исследовательские интервалы без поправки на множество сравнений.", "",
        "| Условие | MCTS минус | Δ Recall@10 [95% ДИ] | Δ nDCG@10 [95% ДИ] |",
        "|---|---|---:|---:|"]
    for condition in conditions:
        for base in ("fixed:C3:pool:greedy", selections[condition]["best_static"]):
            text.append(f"| {condition} | {description(base)} | "
                        f"{effect(condition,'fixed:C3:pool:mcts',base,'recall')} | "
                        f"{effect(condition,'fixed:C3:pool:mcts',base)} |")
    text += ["", "Лучший простой метод выбран на validation; его сравнение с деревом пересчитано "
             "на тех же 500 тестовых пользователях. Он сохраняет свой полный разрешённый каталог.", "",
        "## 4. Отдельная попытка приблизиться к статье", "",
        "Для состояния архива, перехода статьи и нового iALS выбраны множитель λ из {0.1, 1, 10, 100} "
        "и вес добавки η из {0, 0.1, 1}. Критерий — nDCG одного шага на validation, seed0. "
        "Потом эти настройки заморожены для трёх test seeds. Здесь одновременно меняются формула "
        "и настройка состояния; результаты не доказывают отдельный эффект формулы.", "",
        "| Условие | Архив: ×λ; η | Переход статьи: ×λ; η | Новый iALS: ×λ; η |", "|---|---:|---:|---:|"]
    for condition in conditions:
        cells = [f"{selections[condition]['calibration'][v]['multiplier']:g}; "
                 f"{selections[condition]['calibration'][v]['eta']:g}" for v in ("A0", "paper_unit", "C3")]
        text.append(f"| {condition} | {' | '.join(cells)} |")
    text += ["", "### Результаты всех трёх настроенных состояний", "",
        "Полная тестовая группа. В каждой строке одинаковые факторы и выбранные λ/η; "
        "обычный cosine показывает, нужен ли дополнительный воображаемый шаг.", "",
        "| Условие | Состояние | dot nDCG | cosine nDCG | Plan-1 nDCG | Plan-1 Recall |",
        "|---|---|---:|---:|---:|---:|"]
    for condition in conditions:
        for variant in ("A0","paper_unit","C3"):
            cells = [cell(condition,f"cal:{variant}:full:{m}","ndcg") for m in ("dot","cos","plan1")]
            cells += [cell(condition,f"cal:{variant}:full:plan1","recall")]
            text.append(f"| {condition} | {SHORT[variant]} | {' | '.join(cells)} |")
    for metric, label in (("ndcg", "nDCG@10"), ("recall", "Recall@10")):
        text += ["", f"### {label}: сравнение с таблицей 1 статьи", "",
            "Все наши столбцы здесь посчитаны на одной группе из 500 пользователей. "
            "В столбцах статьи — опубликованные средние с другой, точно не восстановленной конфигурацией.", "",
            "| Условие | Статья: Static | Статья: Plan-1 | Статья: Plan-K | Наш dot | Наш cosine | Наш Plan-1 | Наш MCTS |",
            "|---|---:|---:|---:|---:|---:|---:|---:|"]
        for condition in conditions:
            cells = [f"{float(paper[condition,m][metric]):.5f}" for m in ("Static", "Plan-1", "Plan-K")]
            cells += [cell(condition, f"cal:paper_unit:{scope}:{m}", metric, "search", False)
                      for scope, m in (("full", "dot"), ("full", "cos"), ("full", "plan1"), ("pool", "mcts"))]
            text.append(f"| {condition} | {' | '.join(cells)} |")
    text += ["", "### Таблица 2 статьи: dot против cosine внутри Plan-1", "",
        "Наш контроль изолирует сходство: одно состояние iALS, единичный переход, исходная λ, "
        "η=0 у обоих методов; оценка после перехода. Полная тестовая группа, три seeds. "
        "Авторские λ/η неизвестны, поэтому это сравнение направления эффекта, а не идентичной конфигурации.", "",
        "| Условие | Статья: dot Recall | Статья: cos Recall | Наш dot Recall | Наш cos Recall | Статья: dot nDCG | Статья: cos nDCG | Наш dot nDCG | Наш cos nDCG |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for condition in conditions:
        cells=[]
        for metric in ("recall","ndcg"):
            cells += [f"{float(similarity_paper[condition,s][metric]):.5f}" for s in ("dot","cos")]
            cells += [cell(condition,f"fixed:paper_unit:full:plan1_{s}",metric,sd=False) for s in ("dot","cos")]
        text.append(f"| {condition} | {' | '.join(cells)} |")
    text += ["", "В сравнении с таблицей 1 наши четыре столбца используют состояние iALS и единичный переход статьи, "
        "с настройками λ/η, выбранными только на validation. Dot/cosine/Plan-1 оценивают весь разрешённый "
        "каталог; MCTS ограничен общим пулом. Поэтому вклад самого дерева проверяется в разделе 2.", "",
        "**Точное воспроизведение не подтверждено одним совпадением чисел.** Авторы не дали конфигурации "
        "MF, границы split, n для LLN и параметры поиска. Мы сохранили прежние явные предположения. "
        "Наш поиск ограничен фиксированным общим пулом, ветвится по текущей награде; статья описывает "
        "ANN-расширение возле текущего пользователя. Оценка листа у нас — лучшая текущая нормированная "
        "награда, умноженная на оставшуюся геометрическую сумму. Это выбранная нами аппроксимация. "
        "В конце может быть жадное дополнение; фактическая длина исследованного пути сохранена.", "",
        "В формуле статьи награда записана до перехода, а описание Plan-1 говорит об оценке после "
        "воображаемого fold-in. Поэтому дополнительно сохранены варианты с оценкой до перехода "
        "(`plan1_pre`, `greedy_pre`, `mcts_pre`) в полных CSV.", "",
        "## Проверка и файлы", "",
        f"Завершены {proof['validation_jobs']} validation и {proof['test_jobs']} test прогонов. "
        f"Независимо пересчитаны {proof['ranking_rows']:,} выдач. Проверены хеши входов и факторов, "
        "состав пользователей, целевые объекты, отсутствие повторов/просмотренных рекомендаций, "
        "выбор настроек на validation и обязательные математические совпадения.", "",
        "Тестовые периоды уже использовались в прежних исследованиях; это продолжение "
        "исследовательского сравнения. Все условия, включая ухудшения, оставлены в отчёте.", "",
        "[Все средние и SD](aggregate.csv) · [Парные сравнения](paired.csv) · "
        "[Параметры MF](mf_choices.csv) · [Покрытие целей](coverage.csv) · "
        "[Глубина поиска](tree_diagnostics.csv) · [Протокол](PROTOCOL.md) · [Запуск](README.md)", ""]
    (root/"tables_ru.md").write_text("\n".join(text))


if __name__ == "__main__":
    main()
