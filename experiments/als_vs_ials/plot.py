"""Export a short standalone Russian PDF and paired-effect figure."""
import argparse
import csv
import json
from pathlib import Path
import textwrap
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--report", type=Path, required=True)
    args = parser.parse_args()
    root = args.report
    proof = json.loads((root/"verification.json").read_text())
    assert not proof["partial"] and proof["test_jobs"] == 30
    def rows(name):
        with (root/(name+".csv")).open() as handle:
            return list(csv.DictReader(handle))
    selections = json.loads((root/"selections.json").read_text())
    conditions = list(selections)
    aggregate = {(r["condition"], r["cohort"], r["method"]):r for r in rows("aggregate")}
    paired = {(r["condition"],r["cohort"],r["method"],r["baseline"],r["metric"]):r for r in rows("paired")}
    paper = {(r["condition"],r["method"]):r for r in rows("paper_reference")}
    depths=[float(r["searched_length"]) for r in rows("tree_diagnostics")
            if r["method"]=="fixed:C3:pool:mcts" and r["baseline"]=="fixed:C3:pool:greedy"]
    prefix=sum(depths)/len(depths)
    def value(c, m, metric, scope="full", sd=True):
        r = aggregate[c, scope, m]
        result = f"{float(r[metric]):.5f}"
        return result+f" ± {float(r[metric+'_sd']):.5f}" if sd else result
    plt.rcParams.update({"font.family":"DejaVu Sans", "font.size":9,
                         "pdf.fonttype":42, "ps.fonttype":42})
    page_number = 0
    def page(pdf, title, intro, panels, footer):
        nonlocal page_number
        page_number += 1
        fig = plt.figure(figsize=(11.69,8.27))
        fig.text(.045,.95,title,fontsize=17,weight="bold",va="top")
        fig.text(.045,.89,textwrap.fill(intro,140),fontsize=9.5,va="top",linespacing=1.5)
        if len(panels)==1:
            boxes = [(.045,.22,.91,.49)]
        else:
            boxes = [(.045,.46,.91,.28),(.045,.13,.91,.28)]
        for (subtitle, headers, body),box in zip(panels, boxes):
            fig.text(box[0],box[1]+box[3]+.025,subtitle,fontsize=11,weight="bold")
            ax=fig.add_axes(box);ax.axis("off")
            table=ax.table(cellText=body,colLabels=headers,cellLoc="center",loc="center",bbox=[0,0,1,1])
            table.auto_set_font_size(False);table.set_fontsize(7.5 if len(headers)>7 else 8)
            for (r,c),cell in table.get_celld().items():
                cell.set_edgecolor("#d8dee8");cell.set_linewidth(.45)
                if r==0:
                    cell.set_facecolor("#21354e");cell.set_text_props(color="white",weight="bold")
                elif r%2==0:
                    cell.set_facecolor("#f0f3f7")
                if c==0 and r:
                    cell.set_text_props(ha="left")
        fig.text(.045,.08,textwrap.fill(footer,150),fontsize=8,va="top",color="#354458")
        fig.text(.95,.025,str(page_number),ha="right",fontsize=8)
        pdf.savefig(fig);plt.close(fig)
    with PdfPages(root/"comparison_ru.pdf") as pdf:
        methods = [("popularity","Популярность"),("item_norm","Длина вектора"),
                   ("fixed:A0:full:dot","Архив: dot"),("fixed:C3:full:dot","iALS: dot"),
                   ("fixed:C3:full:cos","iALS: cosine"),("fixed:C3:full:plan1","iALS: Plan-1")]
        body = [[c.replace("_"," ")]+[value(c,m,"ndcg") for m,_ in methods] for c in conditions]
        page(pdf,"ALS по истории и новые формулы iALS",
             "Результат: новая формула состояния помогает не везде. Например, на ML-1M GTS nDCG обычного dot "
             f"меняется с {value('ML-1M_GTS','fixed:A0:full:dot','ndcg',sd=False)} "
             f"до {value('ML-1M_GTS','fixed:C3:full:dot','ndcg',sd=False)}, "
             "а на KuaiRec LLN — "
             f"с {value('KuaiRec_LLN','fixed:A0:full:dot','ndcg',sd=False)} "
             f"до {value('KuaiRec_LLN','fixed:C3:full:dot','ndcg',sd=False)}. "
             "В архиве факторы уже обучены через iALS; отличается расчёт пользователя. "
             "Сейчас сравниваем состояния на одних готовых факторах, без нового обучения.",
             [("Сначала обычные бейзлайны: nDCG@10 на полной тестовой группе",
               ["Датасет / split"]+[label for _,label in methods],body)],
             "Среднее ± SD по трём инициализациям; выше лучше. До 2000 пользователей на условие. "
             "Plan-1 отдельно воображает принятие каждого объекта и оценивает cosine после пересчёта пользователя. "
             "Все параметры факторов и исходная λ фиксированы. Полный каталог выдачи: native для ML/KuaiRec, top-5000 train для YAMBDA/VK.")
        methods=[("pool_popularity","Популярность"),("pool_item_norm","Длина вектора"),
                 ("fixed:C3:pool:cos","Cosine"),("fixed:C3:pool:plan1","Plan-1"),
                 ("fixed:C3:pool:greedy","Жадный"),("fixed:C3:pool:mcts","MCTS")]
        panels=[]
        for metric,label in (("ndcg","nDCG@10: качество порядка"),("recall","Recall@10: доля найденных целей")):
            panels.append((label,["Датасет / split"]+[s for _,s in methods],
                [[c.replace("_"," ")]+[value(c,m,metric,"search") for m,_ in methods] for c in conditions]))
        page(pdf,"Что добавляет дерево поверх одного шага?",
             "Стандартный iALS и точный новый переход. Здесь все методы используют одинаковые 500 пользователей "
             "и один пул до 150 кандидатов. Жадный метод выбирает объект и пересчитывает историю десять раз; "
             "MCTS сравнивает разные продолжения. Оба считают каждую воображаемую рекомендацию принятой.",
             panels,f"MCTS: 256 симуляций, ширина 5, горизонт 10, γ=0.95; в среднем {prefix:.2f} позиции "
             f"из дерева и {10-prefix:.2f} жадного дополнения. Награда — cosine после перехода "
             "плюс 0.1/(1+|сдвиг dot|). Рост nDCG без роста Recall может означать перестановку тех же объектов. "
             "Эти числа относятся к отдельной группе и не вычитаются из предыдущей таблицы.")
        variants=[("A0","Архив"),("C0","ALS"),("C1","Вес 1"),("C2","Вес 1+p"),
                  ("C3-bin","iALS binary"),("C3","iALS count"),("C4","iALS strength")]
        panels=[]
        for metric,label in (("ndcg","Один шаг: nDCG@10"),("recall","Один шаг: Recall@10")):
            panels.append((label,["Датасет / split"]+[s for _,s in variants],
                [[c.replace("_"," ")]+[value(c,f"fixed:{v}:full:plan1",metric) for v,_ in variants] for c in conditions]))
        page(pdf,"Какая формула confidence лучше?",
             "Архив учитывает все события; ALS — уникальные положительные объекты. iALS с весом 1 учитывает "
             "весь каталог; 1+p повышает вес просмотренного до 2. Binary даёт вес 1+α без повторов, "
             "count — 1+α×число событий, strength — 1+α×сумма нормированной силы. В каждом столбце одинаковые факторы и λ.",
             panels,"Сила нормируется по train: рейтинг/5 или доля просмотра/прослушивания, ограниченная [0,1]. "
             "В KuaiRec после исходного порога >2 сила всегда 1, поэтому count=strength. "
             "Это сравнение пользовательских состояний; отдельно обученные под каждый confidence факторы здесь не проверялись.")
        panels=[]
        for metric,label in (("ndcg","nDCG@10"),("recall","Recall@10")):
            body=[]
            for c in conditions:
                body.append([c.replace("_"," ")]+[
                    f"{float(paper[c,m][metric]):.5f}" for m in ("Static","Plan-1","Plan-K")]+[
                    value(c,f"cal:paper_unit:{scope}:{m}",metric,"search",False)
                    for scope,m in (("full","dot"),("full","cos"),("full","plan1"),("pool","mcts"))])
            panels.append((label,["Датасет / split","Статья dot","Статья Plan-1","Статья MCTS",
                                  "Наш dot","Наш cosine","Наш Plan-1","Наш MCTS"],body))
        page(pdf,"Насколько приблизились к числам статьи?",
             "Режим с единичным переходом статьи. Множитель λ∈{0.1,1,10,100} и η∈{0,0.1,1} "
             "выбраны по validation Plan-1 nDCG, затем заморожены. Наши числа — средние по трём seeds "
             "на одних 500 test-пользователях. Настройка λ меняет состояние, факторы не переобучаются.",
             panels,"Источник: arXiv:2607.02115v2, таблица 1. Близость одного числа не доказывает воспроизведение "
             "выигрыша над собственным dot. Точные авторские MF/split/search-настройки неизвестны. "
             "Наш MCTS использует фиксированный пул и явную оценку листа; это ограниченная реконструкция.")
        fig,axes=plt.subplots(1,2,figsize=(11.69,8.27),layout="constrained")
        for ax,metric,title in zip(axes,("ndcg","recall"),("Δ nDCG@10","Δ Recall@10")):
            for offset,base_name,color,label in (
                (-.2,"greedy","#2467a8","MCTS − жадный"),
                (0.,"cos","#6c4696","MCTS − cosine"),
                (.2,"best","#b23a48","MCTS − лучший простой")):
                for i,c in enumerate(conditions):
                    base=selections[c]["best_static"] if base_name=="best" else f"fixed:C3:pool:{base_name}"
                    r=paired[c,"search","fixed:C3:pool:mcts",base,metric]
                    mean,low,high=[float(r[k]) for k in ("difference","ci95_low","ci95_high")]
                    ax.errorbar(mean,i+offset,xerr=[[max(0,mean-low)],[max(0,high-mean)]],
                                fmt="o",color=color,capsize=2,label=label if i==0 else None)
            ax.set_yticks(range(len(conditions)),conditions);ax.invert_yaxis()
            ax.axvline(0,color="#555555",lw=.8);ax.set_title(title);ax.grid(axis="x",alpha=.2)
            ax.legend(fontsize=8,loc="best")
        fig.suptitle("Новый iALS: выигрыш дерева с 95% парными интервалами\n"
                     "500 общих пользователей; 10 000 bootstrap; исследовательские сравнения",fontsize=13)
        pdf.savefig(fig)
        fig.savefig(root/"paired_effects.png",dpi=180)
        fig.savefig(root/"paired_effects.pdf")
        plt.close(fig)


if __name__ == "__main__":
    main()
