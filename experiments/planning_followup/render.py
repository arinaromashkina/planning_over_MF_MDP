"""Readable comparison tables and paired-effect figure, using verified aggregates."""
import argparse
import csv
import json
from pathlib import Path

NAMES={'popularity':'Популярность','static_dot':'Обычный dot','static_cos':'Обычный cosine',
       'plan1_unit':'Plan-1, единичная прибавка','plan1_matched':'Plan-1, вес как при обучении',
       'leverage_only':'Только неопределённость vᵀPv','item_norm':'Только длина вектора объекта',
       'greedy':'Жадная последовательность','beam':'Beam: несколько путей',
       'mcts':'MCTS: дерево с продолжением','selected_tree':'Дерево, выбранное на валидации',
       'greedy_tree_width':'Жадный выбор с шириной выбранного дерева',
       'pool_norm':'Длина вектора, внутри пула дерева',
       'pool_popularity':'Популярность, внутри пула дерева',
       'pool_cosine':'Cosine, внутри пула дерева'}


def rows(root,name):return list(csv.DictReader((root/name).open()))


def main():
    p=argparse.ArgumentParser();p.add_argument('--report',type=Path,required=True);args=p.parse_args();root=args.report
    proof=json.loads((root/'verification.json').read_text());assert not proof['partial']
    aggregate=rows(root,'aggregate.csv');paired=rows(root,'paired.csv')
    selections=json.loads((root/'selections.json').read_text())
    text=['# Полные таблицы продолжения исследования','',
        'Recall@10 и nDCG@10: среднее ± выборочное SD по трём инициализациям обучения. '
        'Все методы внутри условия оцениваются на одинаковых пользователях. Метрики в долях. '
        'SD не является доверительным интервалом.','']
    for track,label in [('expanded','Все подходящие пользователи, прежние разбиения'),
                        ('rolling','Новые фиксированные временные окна'),('search','Согласованная награда и более глубокий поиск')]:
        text += [f'## {label}','']
        conditions=sorted({r['condition'] for r in aggregate if r['track']==track})
        for condition in conditions:
            group={r['method']:r for r in aggregate if r['track']==track and r['condition']==condition}
            text += [f"### {condition}: {next(iter(group.values()))['n_users']} пользователей",'',
                     '| Метод | Recall@10 | nDCG@10 |','|---|---:|---:|']
            for method,name in NAMES.items():
                if method not in group:continue
                r=group[method]
                cells=[f"{float(r[m]):.5f} ± {float(r[m+'_sd']):.5f}" for m in ('recall','ndcg')]
                text.append(f"| {name} | {' | '.join(cells)} |")
            selected=selections[track+'/'+condition]
            text += ['',f"На валидации среди popularity/dot/cosine выбран: {NAMES[selected['best_static']]}. "
                     'Длина вектора и vᵀPv — заранее заданные диагностические контроли; они не входили в этот выбор.','']
            if track=='search':text += [f"Выбранное дерево: `{selected['selected_tree_name']}`. "
                'Его строка повторяет beam или MCTS. Все поисковые методы используют одинаковый переход '
                'и dot после перехода; кандидаты ограничены объединением root top50 dot и top50 Plan-1.','']
    text += ['## Парные разности','',
        'Три seed сначала усредняются для каждого пользователя. Затем 10 000 bootstrap-выборок пользователей. '
        '95% интервалы без поправки на множественные сравнения; все выводы исследовательские. '
        'Сравнения с длиной вектора и vᵀPv — диагностические.','',
        '| Серия | Условие | Метод − бейзлайн | Метрика | Разность | 95% интервал |',
        '|---|---|---|---|---:|---:|']
    for r in paired:
        text.append(f"| {r['track']} | {r['condition']} | {NAMES[r['method']]} − {NAMES[r['baseline']]} | {r['metric']} | "
            f"{float(r['difference']):+.5f} | [{float(r['ci95_low']):+.5f}; {float(r['ci95_high']):+.5f}] |")
    (root/'tables_ru.md').write_text('\n'.join(text)+'\n')
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(1,2,figsize=(12,5.5),constrained_layout=True)
    for ax,track,title in zip(axes,('expanded','rolling'),('Original splits, all eligible users','Predeclared rolling windows')):
        conditions=sorted({r['condition'] for r in paired if r['track']==track})
        for offset,baseline,color,label in ((-.13,'static_dot','#2166ac','Plan-1 minus dot'),
                                           (.13,'item_norm','#b2182b','Plan-1 minus item norm')):
            for i,c in enumerate(conditions):
                r=next(r for r in paired if (r['track'],r['condition'],r['method'],r['baseline'],r['metric'])==
                    (track,c,'plan1_matched',baseline,'ndcg'))
                mean,lo,hi=[float(r[k]) for k in ('difference','ci95_low','ci95_high')]
                ax.errorbar(mean,i+offset,xerr=[[mean-lo],[hi-mean]],fmt='o',color=color,
                            capsize=3,label=label if i==0 else None)
        ax.axvline(0,color='#555555',linewidth=1)
        ax.set_yticks(range(len(conditions)),conditions);ax.invert_yaxis()
        ax.set_title(title);ax.set_xlabel('Difference in nDCG@10 (paired 95% interval)');ax.grid(axis='x',alpha=.2)
        ax.legend(fontsize=8,loc='best')
    for ext in ('png','pdf'):fig.savefig(root/('paired_effects.'+ext),dpi=170)
    plt.close(fig)


if __name__=='__main__':main()
