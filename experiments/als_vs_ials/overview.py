"""Short Russian research conclusions, derived from the completed audited tables."""
import argparse
import json
from pathlib import Path
from render import read_csv, description


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--report",type=Path,required=True)
    args=parser.parse_args();root=args.report
    proof=json.loads((root/"verification.json").read_text())
    assert not proof["partial"] and proof["test_jobs"]==30
    selections=json.loads((root/"selections.json").read_text());conditions=list(selections)
    aggregate={(r["condition"],r["cohort"],r["method"]):r for r in read_csv(root,"aggregate")}
    pairs={(r["condition"],r["cohort"],r["method"],r["baseline"],r["metric"]):r
           for r in read_csv(root,"paired")}
    def value(c,m,cohort="full",metric="ndcg"):
        return float(aggregate[c,cohort,m][metric])
    def pair(c,a,b,cohort="full",metric="ndcg"):
        return pairs[c,cohort,a,b,metric]
    def interval(r):
        return f"{float(r['difference']):+.5f} [{float(r['ci95_low']):+.5f}; {float(r['ci95_high']):+.5f}]"
    def supported(a,base,scope):
        return [c for c in conditions if float(pair(c,a,base(c),scope)["ci95_low"])>0]
    tree_gains=supported("fixed:C3:pool:mcts",lambda c:"fixed:C3:pool:greedy","search")
    static_gains=supported("fixed:C3:pool:mcts",lambda c:selections[c]["best_static"],"search")
    depth_rows=[r for r in read_csv(root,"tree_diagnostics")
                if r["method"]=="fixed:C3:pool:mcts" and r["baseline"]=="fixed:C3:pool:greedy"]
    prefix=sum(float(r["searched_length"]) for r in depth_rows)/len(depth_rows)
    text=[
        "# Что получилось: ALS по истории и новые формулы iALS", "",
        "**Новые формулы проверены и сравнены на всех пяти датасетах, LLN и GTS, по трём инициализациям. "
        "Универсального улучшения от перехода на iALS нет. Полное воспроизведение выигрыша статьи пока не подтверждено.**", "",
        "[Короткий PDF с таблицами](comparison_ru.pdf) · [Все методы и метрики](tables_ru.md)", "",
        "Важное различие: архив уже **обучает факторы через iALS**, но строит пользователя только по "
        "положительной истории. Здесь меняем этот расчёт и воображаемый переход на новых формулах; "
        "готовые факторы объектов у сравниваемых методов одинаковы. Это сравнение состояний, "
        "без отдельного обучения факторов под каждый confidence.", "",
        "LLN оставляет последние пять событий каждого пользователя на тест. "
        "GTS отделяет train, validation и test общими временными границами.", "",
        "## 1. Помогает ли новое состояние пользователя само по себе?", "",
        "Сначала обычный dot, **без планирования**. В одном столбце — состояние архива, в другом — "
        "стандартное iALS-состояние с учётом всего каталога и повторов. "
        "nDCG@10 учитывает попадания и их порядок; выше лучше.", "",
        "| Датасет / протокол | Старое состояние: dot | iALS-состояние: dot | Разница [95% ДИ] |",
        "|---|---:|---:|---:|"]
    for c in conditions:
        r=pair(c,"fixed:C3:full:dot","fixed:A0:full:dot")
        text.append(f"| {c} | {value(c,'fixed:A0:full:dot'):.5f} | {value(c,'fixed:C3:full:dot'):.5f} | {interval(r)} |")
    text += ["", "Например, на MovieLens GTS новое состояние помогает, а на KuaiRec LLN — ухудшает "
        "качество. Следовательно, нельзя объяснить все расхождения со статьёй одной неверной формулой.", "",
        "## 2. Сравнение пяти запрошенных confidence", "",
        "Здесь один и тот же Plan-1: отдельно воображаем принятие каждого объекта, пересчитываем "
        "пользователя и оцениваем cosine после перехода. Меняем только веса и соответствующие формулы. "
        "Числа — nDCG@10 на полной тестовой группе, среднее по трём инициализациям.", "",
        "| Датасет / протокол | ALS по истории | iALS: вес 1 | iALS: прибавка 1 | Стандартный iALS | iALS с силой |",
        "|---|---:|---:|---:|---:|---:|"]
    for c in conditions:
        cells=[f"{value(c,f'fixed:{v}:full:plan1'):.5f}" for v in ("C0","C1","C2","C3","C4")]
        text.append(f"| {c} | {' | '.join(cells)} |")
    text += ["", "ALS здесь учитывает каждый уникальный положительный объект один раз. "
        "Постоянный iALS даёт всем объектам вес 1; прибавка 1 делает вес просмотренного равным 2. "
        "Стандартный iALS использует 1+α×число событий, взвешенный — 1+α×сумма нормированной силы. "
        "Отдельные контроли повторов и точного состояния архива есть в полном отчёте.", "",
        "В KuaiRec сила после исходного порога и ограничения [0,1] всегда равна 1: последние два столбца "
        "совпадают по определению. В YAMBDA и VK сила тоже мало меняется; это ограничивает проверку "
        "гипотезы о пользе интенсивности.", "",
        "У силы взаимодействия есть небольшой положительный результат на MovieLens: "
        f"LLN — {value('ML-1M_LLN','fixed:C3:full:plan1'):.5f} → "
        f"{value('ML-1M_LLN','fixed:C4:full:plan1'):.5f}, "
        f"GTS — {value('ML-1M_GTS','fixed:C3:full:plan1'):.5f} → "
        f"{value('ML-1M_GTS','fixed:C4:full:plan1'):.5f}. "
        "Оба 95% парных интервала nDCG целиком выше нуля. Это эффект учёта силы внутри Plan-1, "
        "а превосходство над обычными рекомендациями проверяется отдельно.", "",
        "## 3. Помогает ли именно дерево?", "",
        "Новый стандартный iALS, одинаковые 500 пользователей и одинаковый пул кандидатов "
        "для cosine, Plan-1, жадного выбора и MCTS. Жадный метод последовательно выбирает лучший "
        "объект; MCTS исследует несколько продолжений. Столбец последнего бейзлайна сохраняет "
        "полный разрешённый каталог, но оценён на тех же 500 пользователях.", "",
        f"При бюджете 256 симуляций в выбранной десятке в среднем **{prefix:.2f} позиции из дерева**; "
        f"остальные **{10-prefix:.2f}** достраиваются жадно. Это результат поиска с ограниченным бюджетом.", "",
        "| Датасет / протокол | Cosine | Plan-1 | Жадный | MCTS | Лучший простой метод по validation | Его nDCG |",
        "|---|---:|---:|---:|---:|---|---:|"]
    for c in conditions:
        cells=[f"{value(c,f'fixed:C3:pool:{m}','search'):.5f}" for m in ("cos","plan1","greedy","mcts")]
        base=selections[c]["best_static"]
        text.append(f"| {c} | {' | '.join(cells)} | {description(base)} | {value(c,base,'search'):.5f} |")
    text += ["", f"Положительный 95% парный интервал для MCTS против жадного выбора: "
        f"**{', '.join(tree_gains) if tree_gains else 'ни одного условия'}**. "
        f"Против выбранного на validation простого метода: "
        f"**{', '.join(static_gains) if static_gains else 'ни одного условия'}**. "
        "Локальное улучшение порядка относительно жадного метода не означает превосходства над бейзлайнами.", "",
        "## 4. Что с исходной статьёй?", ""]
    c="ML-1M_LLN"
    plan=value(c,"cal:paper_unit:full:plan1");dot=value(c,"cal:paper_unit:full:dot")
    text += [f"На MovieLens LLN после выбора λ/η только по validation получили Plan-1 "
        f"**{plan:.5f} nDCG**, в статье **0.0612**. Но обычный dot в той же нашей конфигурации "
        f"даёт **{dot:.5f}**. Число Plan-1 близко к статье, а заявленный выигрыш над собственным "
        "dot этим не воспроизводится.", "",
        "Есть и положительный результат настроенного пайплайна на VK_UP LLN, со старым состоянием: "
        f"Plan-1 {value('VK_UP_LLN','cal:A0:full:plan1'):.5f} против "
        f"dot {value('VK_UP_LLN','cal:A0:full:dot'):.5f} и "
        f"популярности {value('VK_UP_LLN','popularity'):.5f} по nDCG. "
        "Парные интервалы этих двух сравнений положительные. "
        f"Обычный cosine при тех же настройках даёт {value('VK_UP_LLN','cal:A0:full:cos'):.5f}; "
        "добавочная польза воображаемого шага относительно cosine не подтверждена.", "",
        "Обычный dot на MovieLens уже достигает опубликованного уровня. Для остальных датасетов "
        "расхождения остаются. В полном отчёте стоят рядом обе таблицы статьи и наши результаты, "
        "включая абляцию dot/cosine. Точные авторские параметры MF, splits и поиска неизвестны. "
        "Для VK внутри недели доступен порядок строк, а не точные timestamps; наш MCTS также имеет "
        "явно описанные отличия в пуле кандидатов и оценке листа.", "",
        "Следующая содержательная проверка — совместный выбор факторов и пользовательского fold-in "
        "на validation для каждой схемы confidence. Эта серия изолировала формулы на фиксированных "
        "факторах; она не выбирала лучшую отдельно обученную модель для каждого веса.", "",
        "## Как проверено", "",
        f"Завершены 10 validation и 30 test прогонов. Независимо пересчитаны **{proof['ranking_rows']:,}** "
        "выдач. Проверены источники, совпадение исходных разбиений, факторы, пользователи, "
        "исключение просмотренного, выбор настроек и обязательные математические совпадения. "
        "25 тестов формул прошли.", "",
        "До 2000 пользователей в полной тестовой группе; 500 в сравнении поиска. Три инициализации сначала "
        "усредняются для каждого пользователя, затем считаются 10 000 парных bootstrap-выборок. "
        "Все цели остаются в знаменателе. Тестовые периоды исследовались раньше, интервалы без поправки "
        "на множество сравнений: результаты исследовательские. Recall@10, SD и все интервалы — "
        "в [полных таблицах](tables_ru.md) и [CSV](paired.csv).", ""]
    (root/"findings_ru.md").write_text("\n".join(text))


if __name__=="__main__":
    main()
