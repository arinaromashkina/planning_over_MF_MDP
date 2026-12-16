"""Readable Russian result tables generated from verified summary CSVs."""
import argparse
import csv
import json
from pathlib import Path


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--summary", required=True)
    p.add_argument("--targets", default="research/reproduction/paper_targets.csv")
    args = p.parse_args()
    root = Path(args.summary)
    rows = list(csv.DictReader((root / "aggregate.csv").open()))
    targets = list(csv.DictReader(Path(args.targets).open()))
    sources = json.loads((root / "sources.json").read_text())
    contrasts = list(csv.DictReader((root / "contrasts.csv").open()))
    assert len(sources) == 30 and all(int(row["n_seeds"]) == 3 for row in rows), "Batch incomplete"

    def row(stage, profile, split, method, cohort=None):
        cohort = cohort or ("full" if stage == "baseline" else "paired256")
        matches = [r for r in rows if (r["stage"], r["profile"], r["split"], r["method"], r["cohort"])
                   == (stage, profile, split, method, cohort)]
        assert len(matches) == 1
        return matches[0]

    def score(r, metric):
        return f'{float(r[metric]):.4f} ± {float(r[metric+"_sd"]):.4f}'

    def table(items, stage, profile, convention="paper"):
        lines = ["| Метод | LLN-5: Recall | LLN-5: nDCG | GTS: Recall | GTS: nDCG |",
                 "|---|---:|---:|---:|---:|"]
        for label, method in items:
            a, b = [row(stage, profile, split, f"{convention}/{method}") for split in ("lln5", "gts")]
            lines.append(f"| {label} | {score(a,'recall')} | {score(a,'ndcg')} | {score(b,'recall')} | {score(b,'ndcg')} |")
        return "\n".join(lines)

    paper = ["| Метод в статье | LLN: Recall | LLN: nDCG | GTS: Recall | GTS: nDCG |",
             "|---|---:|---:|---:|---:|"]
    for method in ("Static-dot", "Plan-1-cos", "Plan-K-cos"):
        a, b = [next(r for r in targets if r["dataset"] == "ML-1M" and r["protocol"] == protocol and r["method"] == method)
                for protocol in ("LLN", "GTS")]
        paper.append(f"| {method} | {score(a,'recall')} | {score(a,'ndcg')} | {score(b,'recall')} | {score(b,'ndcg')} |")
    nlln = row("baseline", "legacy", "lln5", "paper/static_dot")["n_users_min"]
    ngts = row("baseline", "legacy", "gts", "paper/static_dot")["n_users_min"]
    lln1 = row("baseline", "legacy", "lln1", "paper/static_dot")
    lln5 = row("baseline", "legacy", "lln5", "paper/static_dot")
    fixed = row("baseline", "legacy", "lln5", "paper/static_dot", "fixed150")
    varying = row("baseline", "legacy", "lln5", "paper/static_dot", "varying150")
    contrast = next(r for r in contrasts if (r["stage"], r["profile"], r["split"], r["convention"], r["contrast"])
                    == ("baseline", "legacy", "lln5", "paper", "plan1_pre_cos-static_cos"))
    lines = ["# Воспроизведение статьи: первые проверенные результаты на MovieLens-1M", "",
             "**При LLN с пятью отложенными событиями nDCG стал ближе к статье. Заявленный прирост от планирования пока не воспроизведён: в наших основных запусках Plan-1 практически совпадает с обычным cosine-бейзлайном.**", "",
             "Цель — таблицы статьи arXiv:2607.02115v2. Архив `PlanMCTSALS 9.zip` содержит другой экспериментальный вариант: его нельзя просто запустить и считать воспроизведением статьи.", "",
             "Проверяем гипотезу: расхождение возникло из-за разбиения данных и формулы профиля пользователя. Для этого меняем эти условия отдельно и каждый раз оставляем обычный iALS в качестве бейзлайна.", "",
             "Завершены 18 запусков обычных методов и Plan-1, а также 12 сравнений с деревом. Все строки ниже — тестовые результаты: среднее ± стандартное отклонение по трём seed. Метрики от 0 до 1, больше — лучше. Это диагностическое воспроизведение с явно выбранными недостающими настройками; точное совпадение условий статьи не установлено.", "",
             "## 1. Какие числа хотим воспроизвести", "", "\n".join(paper), "",
             "Static-dot — обычный iALS: один профиль пользователя, выдаём десять объектов с наибольшим скалярным произведением. Plan-1 оценивает отдельное воображаемое принятие объекта. Plan-K ищет последовательность принятых объектов деревом MCTS. GRPO в этих запусках не участвует.", "",
             "## 2. Что получилось при формуле состояния из статьи", "",
             f"Во всех строках общие факторы iALS: размерность 64, alpha=40, lambda=1, 20 проходов обучения. LLN-5: {nlln} пользователей, последние пять событий — тест, предыдущие пять — валидация. GTS: {ngts} пользователей; обучение, валидация и тест разделены глобальными датами примерно в пропорции 80/10/10 положительных событий. Перед тестом к истории добавлена уже наблюдённая валидационная часть; факторы не дообучаются. Эти параметры разбиений выбраны нами: статья их не сообщает.", "",
             "Обучается только ALS по ранним оценкам не ниже четырёх звёзд. Plan-1 и дерево используют полученные векторы фильмов и воображаемые положительные взаимодействия; отдельную нейросеть для них не обучаем.", "",
             table([("Обычный iALS, dot", "static_dot"), ("Обычный iALS, cosine", "static_cos"),
                    ("Plan-1: сходство до добавления объекта", "plan1_pre_cos"),
                    ("Plan-1: сходство после добавления объекта", "plan1_post_cos")], "baseline", "legacy"), "",
             "Зачем два Plan-1: формула награды статьи использует профиль до добавления объекта, а текст описывает оценку после fold-in. Обе трактовки показаны явно. В каждой строке коэффициент бонуса выбран только на валидации. Cosine-бейзлайн нужен, чтобы не приписать планированию улучшение от простой смены функции сходства.", "",
             f"На LLN-5 добавка Plan-1 к обычному cosine по Recall равна {float(contrast['recall_delta']):+.6f}, парный 95% интервал [{float(contrast['recall_ci_low']):+.6f}; {float(contrast['recall_ci_high']):+.6f}]. Это отдельно измеренный вклад планирования поверх cosine, а не сравнение с dot.", "",
             f"Проверка разбиения: с одним тестовым событием обычный iALS получил Recall {score(lln1,'recall')}, nDCG {score(lln1,'ndcg')}; с пятью — {score(lln5,'recall')} и {score(lln5,'ndcg')}. Это другие обучающие и оценочные разбиения, а не исправление числа в готовой метрике. Пять событий подсказаны кодом архива; точное n статьи всё ещё неизвестно.", "",
             "## 3. Прямое сравнение с деревом", "",
             "Здесь для каждого протокола взяты одни и те же 256 пользователей во всех методах и seed. Поэтому эти числа сравниваем внутри таблицы; они могут отличаться от полной выборки выше. Дерево использует те же факторы и исходные профили, 128 симуляций, ширину 20, горизонт 10, награду до перехода, дисконтирование 0,95 и выдачу пути по Q. Это фиксированный диагностический бюджет, не восстановленная настройка авторов.", "",
             table([("Обычный iALS, dot", "static_dot"), ("Обычный iALS, cosine", "static_cos"),
                    ("Plan-1: сходство до добавления объекта", "plan1_pre_cos"),
                    ("Plan-K: дерево MCTS", "plank_pre_cos")], "tree", "legacy"), "",
             "Дерево заново ищет кандидатов после каждого изменения профиля. Если выбранный путь в построенном дереве короче десяти позиций, остаток достраивается жадно с обновлением профиля. Длина найденного пути и достроенного остатка сохранены для каждого пользователя; это ограничение вычислительного бюджета, а не полный перебор траекторий.", "",
             "## 4. Что меняется при переносе формулы из архива", "",
             "В архиве профиль строится только по просмотренным объектам с единичным весом. Формула статьи дополнительно учитывает весь каталог и повышенный вес положительных взаимодействий. Ниже меняется только эта формула; общие факторы взяты с параметрами скрипта архива: размерность 48, alpha=40, lambda=0,1, 10 проходов. Это уже второй набор факторов, поэтому сравнение с таблицей выше не изолирует одну причину.", ""]
    lines += [table([("Весь каталог: обычный iALS, dot", "static_dot"),
                     ("Весь каталог: обычный iALS, cosine", "static_cos"),
                     ("Весь каталог: Plan-1 до добавления", "plan1_pre_cos")], "baseline", "archive"), "",
              table([("Только история: обычный iALS, dot", "static_dot"),
                     ("Только история: обычный iALS, cosine", "static_cos"),
                     ("Только история: Plan-1 до добавления", "plan1_pre_cos")], "baseline", "archive", "archive_history"), "",
              "## 5. Что ещё мешает точному совпадению", "",
              f"Скрипт архива оценивает 150 случайных пользователей. Для нашего LLN-5 обычный iALS на фиксированных 150 пользователях даёт Recall {score(fixed,'recall')}; при смене этих пользователей вместе с seed — {score(varying,'recall')}. Полный результат выше не заменён более близким к статье подмножеством. Размер авторской выборки неизвестен.", "",
              "Статья также не даёт точные параметры факторов, даты GTS, выбранные настройки дерева и формулу оценки листа. Архив отличается от неё: другие данные, только LLN, иная формула состояния, другой способ накопления оценок и выдачи дерева. Ветка CatBoost использует полный журнал при обучении и в эти эксперименты не перенесена.", "",
              "Пока выполнена только проверка MovieLens-1M. KuaiRec, YAMBDA, VK_IP и VK_UP в этой новой репликации ещё не запускались. Таблицы прежнего исследования не выдаются за результаты этой репликации.", "",
              "## Проверяемость", "",
              f"Независимо пересчитано {sum(s['verification']['rows_checked'] for s in sources.values()):,} строк метрик; проверены хеши всех файлов каждого из 30 запусков. Recall делит число попаданий на все правильные ответы, nDCG использует бинарную релевантность и log2. В старом счётчике Recall знаменатель ограничивался десятью — для GTS это другая метрика.", "",
              "Все условия, включая второй набор факторов, формулу архива, LLN-1 и выборки по 150 пользователей: [aggregate.csv](aggregate.csv). Разбивка по seed: [per_seed.csv](per_seed.csv). Парные 95% интервалы: [contrasts.csv](contrasts.csv); это исследовательский bootstrap по пользователям после усреднения трёх seed, без поправки на множественные проверки. Протокол: [PROTOCOL.md](PROTOCOL.md). Происхождение результатов: [sources.json](sources.json).", ""]
    (root / "findings_ru.md").write_text("\n".join(lines))


if __name__ == "__main__":
    main()
