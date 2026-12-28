"""Build the defense from the checked-in research summaries; never run experiments."""
from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path

from slide_engine import Slide, render

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
LATEST = ROOT / "research/als_vs_ials"
PAPER = ROOT / "research/paper"
DATASETS = ["ML-1M", "KuaiRec", "YAMBDA", "VK_UP", "VK_IP"]
SOURCES: dict[str, str] = {}
USED: list[dict] = []


def read(path: Path):
    SOURCES[str(path.relative_to(ROOT))] = hashlib.sha256(path.read_bytes()).hexdigest()
    if path.suffix == ".csv":
        with path.open() as handle:
            return list(csv.DictReader(handle))
    return json.loads(path.read_text())


AGG = read(LATEST / "aggregate.csv")
PAIRED = read(LATEST / "paired.csv")
SELECTIONS = read(LATEST / "selections.json")
REF = read(LATEST / "paper_reference.csv")
TABLES = read(PAPER / "tables.json")
OLD_SOURCES = read(PAPER / "sources.json")
FIGURE_SOURCE = read(HERE / "figures/source.json")
for filename, expected in FIGURE_SOURCE["files"].items():
    path = HERE / "figures" / filename
    assert hashlib.sha256(path.read_bytes()).hexdigest() == expected, filename
    SOURCES[str(path.relative_to(ROOT))] = expected
for relative, expected in OLD_SOURCES["sources"].items():
    actual = hashlib.sha256((ROOT / relative).read_bytes()).hexdigest()
    assert actual == expected, f"Changed pilot source: {relative}"
for name in ["verification.json", "provenance.json", "execution_notes.json"]:
    read(LATEST / name)
for name in ["ials_fold_in.pdf", "ials_fold_in.tex"]:
    SOURCES[name] = hashlib.sha256((ROOT / name).read_bytes()).hexdigest()


def record(condition: str, method: str, cohort: str = "full") -> dict:
    rows = [r for r in AGG if (r["condition"], r["method"], r["cohort"]) ==
            (condition, method, cohort)]
    assert len(rows) == 1, (condition, method, cohort)
    USED.append(dict(source="aggregate.csv", **rows[0]))
    return rows[0]


def metric(condition: str, method: str, cohort: str = "full", field: str = "ndcg") -> float:
    return float(record(condition, method, cohort)[field])


def effect(condition: str, method: str, baseline: str, cohort: str = "full",
           field: str = "ndcg") -> dict:
    rows = [r for r in PAIRED if (r["condition"], r["method"], r["baseline"],
            r["cohort"], r["metric"]) == (condition, method, baseline, cohort, field)]
    assert len(rows) == 1, (condition, method, baseline)
    USED.append(dict(source="paired.csv", **rows[0]))
    return {k: float(rows[0][v]) for k, v in
            [("mean", "difference"), ("low", "ci95_low"), ("high", "ci95_high")]}


def fmt(value: float, digits: int = 5) -> str:
    return f"{value:.{digits}f}".replace(".", ",")


def clean(value: str) -> str:
    return value.replace("**", "").replace(".", ",")


def pilot(key: str, row: int, column: int, scale: float = 1, sd: bool = False) -> str:
    raw = TABLES[key]["rows"][row][column].replace("**", "")
    USED.append(dict(source="tables.json", table=key, row=row, column=column, raw=raw))
    mean, deviation = [float(v) for v in raw.split(" ± ")]
    digits = 5 if scale == 100 else 4
    result = fmt(mean/scale, digits)
    return result + " ± " + fmt(deviation/scale, digits) if sd else result


def badge(s: Slide, text: str, pilot_study: bool = False) -> None:
    s.label(text, 42, 91, 876, "orange" if pilot_study else "blue")


SLIDES: list[Slide] = []


def new(title: str, section: str, source: str, notes: str, seconds: int = 45,
        appendix: bool = False) -> Slide:
    s = Slide(title, section, source, notes, seconds, appendix)
    SLIDES.append(s)
    return s


from main_slides import build_main
from backup_slides import build_backup

build_main(new, metric, effect, pilot, fmt, SELECTIONS)
build_backup(new, metric, effect, pilot, fmt)

# Backup slides contain the complete benchmark coverage and explicit controls.
for protocol in ["LLN", "GTS"]:
    s = new(f"Confidence и бейзлайны: {protocol}", "Приложение • все пять датасетов",
            "research/als_vs_ials/aggregate.csv • full cohort • nDCG@10",
            "Все значения — среднее по трём инициализациям факторов. В столбцах Plan-1 "
            "один алгоритм, меняются веса состояния и точный переход. Столбец dot — "
            "стандартный iALS C3 без планирования. Популярность использует частоты train. "
            "C0 не совпадает с архивным A0: C0 считает уникальные позитивы, A0 учитывает "
            "повторы. Это сравнение на фиксированных факторах, без переобучения под каждый вес.",
            0, True)
    badge(s, "TEST • nDCG@10 ↑ • Pop — популярность; dot — стандартный iALS без планирования")
    methods = ["popularity", "fixed:C3:full:dot"] + [f"fixed:{k}:full:plan1" for k in ["C0", "C1", "C2", "C3", "C4"]]
    rows = [[ds]+[fmt(metric(ds+"_"+protocol, m)) for m in methods] for ds in DATASETS]
    s.table(["Данные", "Pop", "dot", "История", "Вес 1", "+1", "Станд.", "Сила"], rows,
            42, 144, [120]+[108]*7, row_h=45, head_h=43, size=17)
    s.text("Пять правых столбцов — Plan-1 с разными confidence.\nВ KuaiRec сила после порога и clipping равна 1: «Станд.» и «Сила» совпадают.",
           42, 433, 876, 20)

for protocol in ["LLN", "GTS"]:
    s = new(f"Полные контроли поиска: {protocol}", "Приложение • все пять датасетов",
            "research/als_vs_ials/aggregate.csv, selections.json • search cohort",
            "Одна и та же группа из 500 пользователей во всех столбцах. Первые четыре метода "
            "используют C3 и общий пул. Лучший простой метод выбирается только по validation "
            "и сохраняет полный разрешённый каталог. Значение Recall приведено для MCTS. "
            "Все прочие Recall, стандартные отклонения и парные интервалы доступны в исходных CSV.",
            0, True)
    badge(s, "TEST • 500 пользователей • nDCG@10, кроме последнего столбца Recall@10")
    rows = []
    for ds in DATASETS:
        c = ds+"_"+protocol
        rows.append([ds]+[fmt(metric(c, "fixed:C3:pool:"+m, "search")) for m in ["cos", "plan1", "greedy", "mcts"]]+
                    [fmt(metric(c, SELECTIONS[c]["best_static"], "search")),
                     fmt(metric(c, "fixed:C3:pool:mcts", "search", "recall"))])
    s.table(["Данные", "Cosine", "Plan-1", "Жадный", "MCTS", "Static*", "MCTS: R"], rows,
            42, 142, [132]+[124]*6, row_h=42, head_h=43, size=18)
    names = {"fixed:A0:full:dot": "dot архива", "popularity": "популярность", "item_norm": "норма объекта",
             "fixed:C1:full:dot": "dot, вес 1", "fixed:C3-bin:full:dot": "dot без повторов"}
    s.text("* Static: " + "; ".join(ds+" — "+names[SELECTIONS[ds+"_"+protocol]["best_static"]] for ds in DATASETS)+".",
           42, 415, 876, 18)

s = new("Парные эффекты: новое состояние и дерево", "Приложение • 95% интервалы",
        "research/als_vs_ials/paired.csv • seed-averaged paired bootstrap, 10 000 выборок",
        "Слева полная группа и сравнение стандартного iALS dot с dot архива. Справа группа "
        "поиска и сравнение MCTS с жадным методом при C3. Интервалы строятся по пользователям "
        "после усреднения трёх seed внутри пользователя. Интервалы номинальные, без поправки "
        "на множественные сравнения; эти тестовые периоды уже использовались в исследовании.",
        0, True)
s.text("Δ nDCG: iALS dot − dot архива", 42, 107, 430, 20, True, "blue")
s.text("Δ nDCG: MCTS − жадный", 510, 107, 408, 20, True, "blue")
conditions = [ds+"_"+p for ds in DATASETS for p in ["LLN", "GTS"]]
left = [dict(label=c.replace("_", " "), **effect(c, "fixed:C3:full:dot", "fixed:A0:full:dot")) for c in conditions]
right = [dict(label=c.replace("_", " "), **effect(c, "fixed:C3:pool:mcts", "fixed:C3:pool:greedy", "search")) for c in conditions]
s.forest(left, 42, 153, 430, 27, (-.045, .035), numbers=False)
s.forest(right, 510, 153, 408, 27, (-.015, .01), numbers=False)
s.text("Цвет: интервал выше / ниже 0. Серый: интервал включает 0.", 42, 476, 876, 18, ink="gray")

for protocol in ["LLN", "GTS"]:
    s = new(f"Статья и наши результаты: {protocol}", "Приложение • воспроизведение",
            "research/als_vs_ials/paper_reference.csv и aggregate.csv • nDCG@10",
            "Это сопоставление масштаба метрик, а не парный статистический тест против "
            "статьи: исходные пользовательские результаты авторов недоступны. Наши dot и "
            "Plan-1 здесь используют состояние paper_unit и калибровку по validation, full "
            "cohort. Наш MCTS использует те же калиброванные параметры, но search cohort "
            "из 500 пользователей. Не следует сравнивать его напрямую с full-столбцами "
            "как будто это одинаковая группа. Полные парные поисковые контроли даны отдельно.",
            0, True)
    badge(s, "nDCG@10 ↑ • наши dot / Plan-1: full; MCTS: 500 search • единичный переход статьи")
    rows = []
    for ds in DATASETS:
        c = ds+"_"+protocol
        refs = {r["method"]: float(r["ndcg"]) for r in REF if r["condition"] == c}
        rows.append([ds, fmt(refs["Static"]), fmt(refs["Plan-1"]), fmt(refs["Plan-K"]),
                     fmt(metric(c, "cal:paper_unit:full:dot")),
                     fmt(metric(c, "cal:paper_unit:full:plan1")),
                     fmt(metric(c, "cal:paper_unit:pool:mcts", "search"))])
    s.table(["Данные", "Статья:\nStatic", "Статья:\nPlan-1", "Статья:\nPlan-K",
             "Наш\ndot", "Наш\nPlan-1", "Наш\nMCTS"], rows,
            42, 143, [132]+[124]*6, row_h=42, head_h=53, size=18)
    s.text("Полного воспроизведения относительного выигрыша нет.\nНеизвестны авторские настройки; отличаются подготовка данных, пул и leaf value.",
           42, 433, 876, 20)

s = new("Данные и правила сравнения", "Приложение • воспроизводимость",
        "research/als_vs_ials/provenance.json, coverage.csv, PROTOCOL.md",
        "Данные основной серии: ML-1M, KuaiRec и полные доступные публичные входы YAMBDA/VK "
        "после описанной подготовки. YAMBDA использует 50M listens; VK — официальные "
        "публичные VK-LSVD UP/IP, при этом точные внутринедельные времена неизвестны. "
        "В ранних пилотах YAMBDA/VK были приближёнными срезами; их оценки confidence в этой "
        "презентации заменены новой основной серией. В пилотах среды и GRPO используются "
        "ML-1M/KuaiRec, с явно отдельным протоколом.", 0, True)
s.table(["Данные", "Положительное событие", "Разрешённые действия"],
        [["ML-1M", "Оценка ≥ 4", "Доступный каталог"],
         ["KuaiRec", "Watch ratio > 2", "Доступный каталог"],
         ["YAMBDA", "Прослушано ≥ 80%", "Train top-5000"],
         ["VK_UP / VK_IP", "Позитив по подготовке VK-LSVD", "Train top-5000"]],
        42, 110, [190, 392, 294], row_h=45, head_h=43, size=20)
s.text("Обучение факторов и матрица iALS: весь подготовленный каталог.\nВ знаменателе Recall остаются все цели; просмотренное исключается.\nVK: известна неделя + порядок строк, а не точное время события.",
       42, 353, 876, 21)
s.text("Пилоты KuaiRec: watch ratio ≥ 0,8; с основной серией напрямую не сравниваются.",
       42, 469, 876, 18, True, "orange")

s = new("Обновление профиля: архив, статья, точный iALS", "Приложение • формулы",
        "research/als_vs_ials/PROTOCOL.md; ials_fold_in.pdf; arXiv:2607.02115v2",
        "Архив и статья не тождественны. Архив использует history-only fold-in с "
        "повторами поверх уже обученных iALS-факторов. Статья использует каталоговую "
        "матрицу в корне и добавляет единичный позитивный вклад. Точный переход меняет "
        "конкретные c и p, поэтому коэффициенты delta и kappa могут различаться. "
        "Для неизвестного объекта C1 меняет правую часть b, но не A. Для C2 первое "
        "принятие меняет c с 1 на 2 и p с 0 на 1. В стандартном C3 это переход "
        "с c=1 к c=1+alpha. Все случаи следуют из одной формулы.", 0, True)
s.table(["Вариант", "Корневое состояние", "Первый позитив: (δ, κ)"],
        [["Архив A0", "История с повторами; фон 0", "(1, 1)"],
         ["Статья: paper_unit", "iALS по каталогу", "(1, 1), добавление"],
         ["Точный C1: вес 1", "Весь каталог; c = 1", "(0, 1)"],
         ["Точный C2: прибавка 1", "Весь каталог; c = 1 + p", "(1, 2)"],
         ["Точный C3: стандартный", "Весь каталог; c = 1 + αn", "(α, 1 + α)"]],
        42, 110, [280, 350, 246], row_h=49, head_h=45, size=19)
s.text("A′ = A + δvvᵀ; b′ = b + κv.\nУсловие существования обновления: 1 + δℓ ≠ 0; в экспериментах A положительно определена.",
       42, 423, 876, 20)

s = new("Поиск: какую награду оптимизируем", "Приложение • цель и бюджет поиска",
        "research/als_vs_ials/PROTOCOL.md • основная фиксированная серия",
        "Основная серия поиска оценивает cosine после воображаемого перехода и добавляет "
        "бонус устойчивости, который больше при меньшем изменении dot-оценки. Это отдельная "
        "суррогатная награда, она не тождественна Recall или nDCG. Поэтому улучшение найденной "
        "наградой траектории не гарантирует улучшения метрики. В исходной статье награда "
        "записана через сходство до перехода; такой вариант также сохранён как контроль "
        "paper_unit_pre. В нашей реализации пул фиксирован в корне; это отличие от "
        "ANN-расширения около текущего профиля в статье. Оценка листа — документированная "
        "эвристика, так как авторская формула полностью не задана.", 0, True)
s.equation(r"r(s,a)=\cos(u^+,v_a)+\frac{\eta}{1+|\Delta_{\rm dot}(s,a)|}",
           140, 112, 700, 64)
s.equation(r"\tau^*=\arg\max_\tau\sum_{t=0}^{9}\gamma^t r(s_t,a_t),\quad"
           r"\Delta_{\rm dot}=(u^+-u)^\top v_a",
           75, 202, 810, 64)
s.text("η = 0,1; γ = 0,95. Общий пул: объединение top-50 dot / cosine / Plan-1.\nMCTS: 256 симуляций, ширина 5, c_UCT = 0,1; чтение пути по Q.\nЛист: лучшая текущая награда × остаток геометрической суммы.",
       42, 308, 876, 21)
s.takeaway("Награда поиска — приближение; качество проверяем отдельно по Recall и nDCG.",
           y=459, size=20)

s = new("Модели среды: детали проверки и калибровки", "Приложение • validation",
        "research/paper/tables.json: dynamics, calibration, world_effects",
        "Под Neural имеется в виду GRU-переход латентного состояния, обучаемый через "
        "предсказание наблюдаемых откликов. Прямой разметки правильного латентного состояния "
        "нет. Аналитический вариант использует калиброванные вероятности, нейросетевой "
        "не проходил эквивалентную калибровку. Независимый основной judge J0 не прошёл "
        "предварительно заданный порог ECE 0,05. У дополнительного J1 лучше GTS, но менять "
        "главного оценщика после просмотра результатов было бы некорректно. GRPO-SIM "
        "не завершён и не представлен как полученный результат.", 0, True)
badge(s, "ПИЛОТ • прогноз 3-го ролика: GTS 223 последовательности / 125 пользователей", True)
s.table(["Обновление между роликами", "LogLoss ↓, mean ± SD"],
        [[name, pilot("dynamics", i, 2, sd=True)] for i, name in enumerate(
            ["Состояние не меняется", "Формула iALS", "Обученный GRU-переход"])],
        42, 139, [590, 286], row_h=40, head_h=43, size=21)
s.text("LLN: 2 последовательности / 1 пользователь — вывод невозможен.", 42, 326, 876, 21)
s.text("Основной judge J0: ECE 0,0729–0,0740 > 0,05 в GTS.\nДополнительный J1: 0,0394–0,0441; менять основной judge post hoc нельзя.",
       42, 378, 876, 21)
s.takeaway("GRPO в обученном симуляторе — следующая задача, не результат этой серии.", y=470, size=19)

s = new("GRPO: бюджеты и парные сравнения", "Приложение • validation, offline LIST",
        "research/paper/tables.json: grpo_effects; research/paper/manuscript_ru.md",
        "GRPO-Recall сравнивается по Recall. В таблице интервалы выражены в процентных "
        "пунктах, в отличие от долей в основной таблице. GRPO использовал 200 сборов "
        "данных по 32 корневых состояния и 8 списков, по два шага оптимизации на сбор; "
        "REINFORCE делал один. SFT имел 80 шагов, дополнительный SFT ещё 400. "
        "У MCTS были глубина 3, 128 траекторий и ширина 20. Поэтому бюджеты и целевые "
        "награды пайплайнов различаются; оценка изолированного эффекта оптимизатора "
        "потребует отдельного эксперимента.", 0, True)
badge(s, "ПИЛОТ • Δ Recall@10, процентные пункты • GRPO-Recall минус указанный контроль", True)
s.table(["Контроль", "ML-1M: Δ [95% ДИ]", "KuaiRec: Δ [95% ДИ]"],
        [[TABLES["grpo_effects"]["rows"][i][0]]+
         [clean(v) for v in TABLES["grpo_effects"]["rows"][i][1:]]
         for i in [0, 1, 2, 5]], 42, 139, [294, 291, 291], row_h=56, head_h=44, size=18)
s.text("GRPO: 200 сборов × 32 контекста × 8 списков; 2 шага на сбор.\nREINFORCE: 1 шаг на сбор. SFT: 80 шагов; extra-SFT: ещё 400.\nMCTS: глубина 3, 128 траекторий, ширина 20; награда отличается от LIST.",
       42, 425, 876, 18)

s = new("GRPO и все бейзлайны: разброс nDCG", "Приложение • validation, GTS",
        "research/paper/tables.json: grpo • доли; среднее ± SD, не доверительный интервал",
        "Таблица дополняет основную сравнением с cosine и Plan-1 и показывает разброс "
        "трёх инициализаций обучаемых политик. Факторы во всех строках фиксированы, seed17. "
        "Статические методы и дерево детерминированы и вычислены один раз: нулевой SD "
        "здесь не означает повторное обучение и отсутствие статистической неопределённости. "
        "Парные интервалы по пользователям приведены на предыдущем слайде. Все метрики "
        "переведены из исходного масштаба ×100 в доли.", 0, True)
badge(s, "ПИЛОТ • те же пользователи, цели, top-100 пулы и факторы • nDCG@10 ↑", True)
s.table(["Метод", "ML-1M: mean ± SD", "KuaiRec: mean ± SD"],
        [[TABLES["grpo"]["rows"][i][0], pilot("grpo", i, 2, 100, True),
          pilot("grpo", i, 4, 100, True)] for i in range(9)],
        42, 138, [330, 273, 273], row_h=32, head_h=42, size=18)
s.text("У fixed-методов SD = 0: это один детерминированный расчёт при общих факторах.",
       42, 474, 876, 18, ink="gray")

s = new("GRPO и все бейзлайны: Recall", "Приложение • validation, GTS",
        "research/paper/tables.json: grpo • доли; среднее ± SD, не доверительный интервал",
        "Абсолютные значения Recall дополняют таблицу nDCG и парные разности. "
        "Пользователи, цели, пулы и факторы совпадают для всех строк. На MovieLens "
        "обычный dot сильнее политик. На KuaiRec основной выигрыш возникает при SFT, "
        "а GRPO дополнительно улучшает SFT. SD отражает три инициализации политик, "
        "но не неопределённость от переобучения факторов. Для детерминированных "
        "методов указан нулевой SD одного расчёта.", 0, True)
badge(s, "ПИЛОТ • те же пользователи, цели, top-100 пулы и факторы • Recall@10 ↑", True)
s.table(["Метод", "ML-1M: mean ± SD", "KuaiRec: mean ± SD"],
        [[TABLES["grpo"]["rows"][i][0], pilot("grpo", i, 1, 100, True),
          pilot("grpo", i, 3, 100, True)] for i in range(9)],
        42, 138, [330, 273, 273], row_h=32, head_h=42, size=18)
s.text("Средние и SD переведены из исходного масштаба ×100 в доли.",
       42, 474, 876, 18, ink="gray")

s = new("Источники и проверяемые артефакты", "Приложение • навигация",
        "Все пути относительно корня planning_over_MF_MDP; хеши — source_manifest.json",
        "Показанные цифры читаются скриптом из сохранённых CSV и JSON, а не перепечатываются "
        "вручную. В манифесте указаны хеши источников и использованные записи. Для ранних "
        "пилотов проверено совпадение всех 30 файлов с отчётным source manifest. "
        "Основная серия сопровождается независимой проверкой 5 469 331 выдач. "
        "В PPTX редактируются текст, таблицы и схемы; исходный LaTeX формул сохранён "
        "в заметках. PDF и PPTX построены из одной спецификации слайда.", 0, True)
for i, (head, body) in enumerate([
    ("[1] Исходная статья", "M. Trapeznikov, M. Utushkin. Planning over Matrix-Factorization MDPs for Candidate Generation.\nKDD CJ Workshop, 2026; arXiv:2607.02115v2. Рис. 3 — источник иллюстрации."),
    ("Основная серия: iALS, confidence и поиск", "research/als_vs_ials/findings_ru.md • tables_ru.md\naggregate.csv • paired.csv • PROTOCOL.md"),
    ("Outcome, модели среды и GRPO", "research/paper/manuscript_ru.md • tables.json • sources.json\nresearch/report/stage2/ • research/report/tree_grpo/"),
    ("Пересборка презентации", "final_presentation/build_presentation.py\nREADME.md • speaker_notes_ru.md • source_manifest.json")]):
    yy = 105+i*95
    s.text(head, 42, yy, 876, 21, True, "blue")
    s.text(body, 42, yy+30, 876, 18)


if __name__ == "__main__":
    total = sum(s.seconds for s in SLIDES if not s.appendix)
    assert 12*60 <= total <= 15*60, total
    main_slides = [s for s in SLIDES if not s.appendix]
    backup_slides = [s for s in SLIDES if s.appendix]
    render(main_slides, HERE)
    render(backup_slides, HERE, basename="appendix_research")
    manifest = dict(
        research_scope="Completed test comparisons and separately labeled validation pilots",
        sources=SOURCES,
        pilot_source_hashes_verified=len(OLD_SOURCES["sources"]),
        main_slides=sum(not s.appendix for s in SLIDES),
        appendix_slides=sum(s.appendix for s in SLIDES),
        planned_duration_seconds=total,
        metric_units="Ranking metrics in fractions unless explicitly labeled percentage points",
        author="Ромашкина Арина",
        supervisors=["Максим Утушкин", "Александр Дьяконов"],
        course="Научная студия",
        figure_sources=[FIGURE_SOURCE],
        formula_sources=["ials_fold_in.pdf", "ials_fold_in.tex"],
        separate_appendix=True,
        used_records=USED,
    )
    (HERE/"source_manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2)+"\n")
    print(json.dumps({k: v for k, v in manifest.items() if k not in ["sources", "used_records", "figure_sources"]}, ensure_ascii=False))
