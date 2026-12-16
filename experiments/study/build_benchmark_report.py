"""Build a Russian benchmark report from verified CSV/JSON artifacts (stdlib only)."""
from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path
import re
import statistics

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / 'research/paper'
S1 = ROOT / 'research/report/tables'
S2 = ROOT / 'research/report/stage2'
BATCH = ROOT / 'outputs/study/stage2_20261216'
SOURCES = set()
TABLES = {}


def read_csv(path):
    SOURCES.add(path)
    with path.open() as stream:
        return list(csv.DictReader(stream))


def read_json(path):
    SOURCES.add(path)
    return json.loads(path.read_text())


def add_table(key, caption, headers, rows, note='', align=None):
    TABLES[key] = dict(caption=caption, headers=headers, rows=rows, note=note,
                       align=align or ('L' + 'r' * (len(headers)-1)))


def mean_sd(values):
    assert len(values) == 3, values
    return statistics.mean(values), statistics.stdev(values)


def cell(mean, sd, scale=1, best=False, digits=3):
    value = f'{mean*scale:.{digits}f} ± {sd*scale:.{digits}f}'
    return f'**{value}**' if best else value


def build_tables():
    summary = read_csv(S1/'confidence_summary.csv')
    inventory = read_csv(S1/'run_inventory.csv')
    contrasts1 = read_csv(S1/'confidence_contrasts.csv')
    contrasts2 = read_csv(S2/'contrasts.csv')
    matched_dir = S2.parent/'tree_grpo'
    matched_summary = read_csv(matched_dir/'summary.csv')
    matched_coverage = read_json(matched_dir/'coverage.json')
    assert matched_coverage['verified_datasets'] == ['ML-1M', 'KuaiRec']
    assert matched_coverage['full_cohorts'] and not matched_coverage['test_evaluated']
    assert matched_coverage['users'] == {'ML-1M': 481, 'KuaiRec': 1000}
    contrasts2 += [{**row, 'kind': 'grpo'} for row in read_csv(matched_dir/'contrasts.csv')]
    assert len(inventory) == 30
    assert read_json(S2/'coverage.json')['verified'] == 18
    add_table('questions', 'С чем сравниваем каждое изменение: уже измеренные бейзлайны.',
        ['Задача', 'Бейзлайн', 'Что пробуем добавить'], [
        ['Выбрать 10 объектов', 'Популярность; обычный iALS без планирования.', 'Другие веса истории и поиск будущих действий.'],
        ['Предсказать просмотр ролика', 'Одна частота для всех; логистическая регрессия; обычная MLP.', 'Геометрию iALS и последние 20 событий.'],
        ['Обновить профиль после реакции', 'Не менять профиль; обновить его формулой iALS.', 'Научить нейросеть менять профиль.'],
        ['Обучить выбор списка', 'SFT, SFT с большим бюджетом, REINFORCE.', 'GRPO с наградой за качество списка.'],
        ], align='LLL')
    roots = {(r['dataset'],r['protocol']):int(r['users']) for r in inventory}
    data = [('ML-1M','1 000 209','Оценка ≥ 4; сила = rating/5.'),
            ('KuaiRec','4 494 578','Small matrix; watch ratio ≥ 0,8.'),
            ('YAMBDA','492 320','1% hash-пользователей из official 50M listens; 86 пользователей до фильтров.'),
            ('VK_IP','1 225 409','Приближённый срез top-1% объектов раннего train.'),
            ('VK_UP','785 991','Приближённый срез top-1% пользователей раннего train.')]
    add_table('data', 'Использованные данные и число пользователей в сравнении confidence.',
        ['Данные', 'События', 'LLN: n', 'GTS: n', 'Определение и ограничения'],
        [[name,format(sum(read_json(ROOT/next(r['path'] for r in inventory if r['dataset']==name and r['protocol']=='GTS' and r['seed']=='17')/'split_manifest.json')['window_events'].values()),',' ).replace(',',' '),str(roots[(name,'LLN')]),str(roots[(name,'GTS')]),desc] for name,events,desc in data],
        'Количество событий дано после подготовки данных по разбиению GTS. n — реально оценённые пользователи, а не размер всего датасета. VK_IP/GTS с n=2 — только техническая проверка.', align='lrrrL')
    add_table('schemes', 'Что меняем в весах пользовательской истории.',
        ['Метод', 'Вес объекта', 'Что означает'], [
        ['**Обычный iALS (C3)**', '$1+4n_i$', 'Каждое принятие добавляет вес 4.'],
        ['C0 — только история', '$p_i$', 'Вес 0 у неизвестных, 1 у известных.'],
        ['C1 — постоянный вес', '$1$', 'Одинаковый вес всего каталога.'],
        ['C2 — прибавка +1', '$1+p_i$', 'Вес 1 у неизвестных, 2 у известных.'],
        ['C4 — сила взаимодействия', '$1+4\\sum_e x_e/\\mu_F$', 'Вес растёт с силой взаимодействия.'],
        ['C3-bin — без числа повторов', '$1+4p_i$', 'Только факт принятия, без повторов.'],
        ], '$n_i$ — число положительных событий; $p_i=\\mathbf{1}[n_i>0]$. $x_e$ — сила события, $\\mu_F$ — её среднее на положительных событиях обучения. C3 — бейзлайн.', align='LlL')
    datasets = ['ML-1M','KuaiRec','YAMBDA','VK_IP','VK_UP']
    entries = [('C3.pop.common_root','Популярность в пуле'),
               ('C3.static_dot.common_root','iALS: dot'),
               ('C3.static_cos.common_root','iALS: cosine (C3)'),
               ('C0.static_cos.common_root','Только история (C0)'),
               ('C1.static_cos.common_root','Постоянный вес (C1)'),
               ('C2.static_cos.common_root','Прибавка +1 (C2)'),
               ('C4.static_cos.common_root','Сила события (C4)'),
               ('C3-bin.static_cos.common_root','Без повторов (C3-bin)')]
    for proto in ['GTS','LLN']:
        headers=['Метод']+[f'{ds}'+('†' if ds=='VK_IP' and proto=='GTS' else '') for ds in datasets]
        lookup={(r['dataset'],r['method_id']):r for r in summary if r['protocol']==proto}
        for metric,display in [('recall','Recall@10'),('ndcg','nDCG@10')]:
            maxima={ds:max(float(lookup[(ds,method)][metric+'_mean']) for method,_ in entries) for ds in datasets}
            rows=[]
            for method,label in entries:
                row=[label]
                for ds in datasets:
                    r=lookup[(ds,method)]; mean=float(r[metric+'_mean']); sd=float(r[metric+'_std'])
                    row.append(cell(mean,sd,100,abs(mean-maxima[ds])<1e-12 and not(ds=='VK_IP' and proto=='GTS')))
                rows.append(row)
            key=f'confidence_{proto}_{metric}'
            add_table(key, f'{proto}: {display} × 100 ↑. Бейзлайны и изменение confidence.',headers,rows,
                'Общий персональный пул из 100 объектов. '+
                ('† VK_IP/GTS: всего 2 пользователя; вывод ненадёжен.' if proto=='GTS' else 'YAMBDA — пилот; оба VK — приближённые срезы.'))
            TABLES[key]['groups']={0:'Бейзлайны: без планирования',3:'Меняем confidence; ранжирование по cosine'}
    effect_rows=[]
    for hypothesis,label in [('H01','C1 − C0: фон каталога'),('H02a','C2 − C1: прибавка +1'),('H02c','C4 − C3: интенсивность')]:
        row=[label]
        for ds in ['ML-1M','KuaiRec']:
            r=next(r for r in contrasts1 if r['protocol']=='GTS' and r['dataset']==ds and r['hypothesis']==hypothesis)
            row.append(f"{100*float(r['delta']):+.4f} [{100*float(r['ci_low']):+.4f}; {100*float(r['ci_high']):+.4f}]")
        effect_rows.append(row)
    add_table('confidence_effects','Парные изменения Recall@10 в GTS, процентные пункты.',['Сравнение','ML-1M','KuaiRec'],effect_rows,
        'В скобках — номинальный 95% пользовательский bootstrap-интервал; seed сначала усредняются внутри пользователя.')
    world=read_csv(S2/'world_user_metrics.csv')
    world_stats={}
    for proto in ['GTS','LLN']:
        for name in sorted({r['model'] for r in world}):
            vals=[]
            for seed in ['17','41','97']:
                rr=[float(r['logloss']) for r in world if r['protocol']==proto and r['model']==name and r['seed']==seed]
                if rr:vals.append(statistics.mean(rr))
            if vals:world_stats[(proto,name)]=mean_sd(vals)
    model_names=[
        ('Q0','Одинаковая вероятность для всех','Считаем долю принятий; сети нет.'),
        ('Qdot','Два балла iALS: dot и cosine','Коэффициенты логистической регрессии.'),
        ('X0','Профиль iALS + показанный ролик','MLP, предсказывающую принятие.'),
        ('X1','Тот же вход + leverage','Ту же MLP с одним новым признаком.'),
        ('X2-fresh','То же + сдвиг от принятия','Ту же MLP ещё с одним признаком.'),
        ('A-wide','Профиль iALS + ролик + leverage','Более широкую MLP; контроль размера.'),
        ('B-GRU','Профиль, ролик, leverage и 20 событий по порядку','GRU для истории + MLP отклика.'),
        ('Set20','Те же 20 событий, без их порядка','Кодировщик усреднённой истории + MLP.'),
        ('B-shuffle','Те же события, порядок перемешан','GRU + MLP; контроль роли порядка.')]
    mins={proto:min(world_stats[(proto,n)][0] for n,_,_ in model_names) for proto in ['GTS','LLN']}
    add_table('world','Что обучаем для прогноза «пользователь посмотрит ≥80% ролика»: LogLoss ↓.',
        ['Что видит модель до показа','Что обучаем на прошлых показах','GTS','LLN'],
        [[label,learned]+[cell(*world_stats[(proto,name)],best=abs(world_stats[(proto,name)][0]-mins[proto])<1e-12,digits=4) for proto in ['GTS','LLN']] for name,label,learned in model_names],
        'KuaiRec. Для всех строк цель одна: вероятность принятия именно показанного ролика. GTS: 9521 показ, 256 пользователей; LLN: 199 показов, 91 пользователь.',align='LLrr')
    TABLES['world']['groups']={0:'Бейзлайны прогноза отклика',3:'Проверяемые добавления и контрольные варианты'}
    def contrast_row(kind,ds,proto,method,control,metric,scale=1):
        r=next(r for r in contrasts2 if r['kind']==kind and r['dataset']==ds and r['protocol']==proto and r['method']==method and r['control']==control and r['metric']==metric)
        if r['ci_low']=='':return f"{scale*float(r['delta']):+.4f}; интервал недоступен"
        return f"{scale*float(r['delta']):+.4f} [{scale*float(r['ci_low']):+.4f}; {scale*float(r['ci_high']):+.4f}]"
    add_table('world_effects','Геометрия и порядок: парное изменение LogLoss (отрицательное лучше).',['Сравнение','GTS','LLN'],
        [[label]+[contrast_row('world','KuaiRec',proto,a,b,'logloss') for proto in ['GTS','LLN']] for label,a,b in [
        ('Добавили leverage к MLP','X1','X0'),('Затем добавили сдвиг оценки','X2-fresh','X1-fresh'),('Добавили упорядоченную историю','B-GRU','X1'),('История по порядку − без порядка','B-GRU','Set20'),('История по порядку − перемешанная','B-GRU','B-shuffle')]],
        '95% описательные интервалы по пользователям. Они не включают неопределённость от переобучения факторов.')
    dynamics=[
        ('C-static.step3','Профиль не меняется','Кодировщик начального профиля и сеть отклика.'),
        ('A-analytic.step3','Профиль меняется по формуле iALS','Только сеть отклика; правило обновления фиксировано.'),
        ('C-neural.step3','Профиль меняет нейросеть GRU','Кодировщик, правило обновления и сеть отклика — совместно.')]
    add_table('dynamics','Что происходит с профилем после первого и второго роликов: ошибка прогноза третьего.',
        ['После каждого промежуточного отклика','Что обучаем по данным','GTS: LogLoss ↓'],
        [[label,learned,cell(*world_stats[('GTS',name)],best=name=='A-analytic.step3',digits=4)] for name,label,learned in dynamics],
        'KuaiRec/GTS: 223 последовательности от 125 пользователей. Меньше — лучше. В LLN только 2 последовательности от 1 пользователя: пригодной для сравнения оценки нет.',align='LLr')
    TABLES['dynamics']['groups']={0:'Базовые варианты обновления',2:'Проверяемый вариант: обучаемое обновление профиля'}
    policy_records=[]
    for run in read_csv(S2/'inventory.csv'):
        if run['kind'] not in ['grpo','planning']:continue
        for row in read_csv(BATCH/run['run']/'summary.csv'):
            policy_records.append({**run,**row})
    def policy_stats(kind,ds,proto,name,metric):
        if kind == 'grpo' and name in ['Plan1-cos', 'PlanK-study']:
            assert proto == 'GTS'
            row = next(r for r in matched_summary if r['dataset'] == ds and r['method_id'] == name)
            return float(row[metric]), 0.
        vals=[float(r[metric]) for r in policy_records if r['kind']==kind and r['dataset']==ds and r['protocol']==proto and r['method_id']==name]
        return mean_sd(vals)
    for key,names2,title in [
        ('outcomes',[('optimistic','Всегда принять'),('binary','Принять или пропустить'),('no_update','Не обновлять профиль')],'Влияние результата взаимодействия на готовый список: KuaiRec.'),
        ('planning',[('C3.static_cos','iALS без планирования'),('C3.plan1_cos','iALS + одношаговый бонус'),('C3.PlanK-study','iALS + дерево поиска')],'Глубина поиска при C3: KuaiRec.')]:
        rows=[]
        for name,label in names2:
            row=[label]
            for proto in ['GTS','LLN']:
                for metric in ['recall','ndcg']:
                    row.append(cell(*policy_stats('planning','KuaiRec',proto,name,metric),scale=100))
            rows.append(row)
        add_table(key,title,['Метод','GTS R@10','GTS N@10','LLN R@10','LLN N@10'],rows,
            'R@10 = Recall@10 × 100; N@10 = nDCG@10 × 100. По 256 пользователей на протокол. '+('Три seed модели отклика и семплирования; 16 частиц. Это построение общего списка, а не адаптивный диалог.' if key=='outcomes' else 'Факторы фиксированы: эти три планировщика детерминированы и совпадают между повторами.'))
    names3=[('Static-cos','iALS: cosine'),('Static-dot','iALS: dot'),('Plan1-cos','Одношаговый выбор'),('PlanK-study','Дерево MCTS'),('SFT','SFT: обучение по логам'),('SFT-extra','SFT: больше шагов'),('REINFORCE-R6','REINFORCE · Recall'),('GRPO-R6','GRPO · Recall'),('GRPO-R7','GRPO · nDCG')]
    maxima={(ds,m):max(policy_stats('grpo',ds,'GTS',name,m)[0] for name,_ in names3) for ds in ['ML-1M','KuaiRec'] for m in ['recall','ndcg']}
    add_table('grpo','Offline LIST: сравнение политик в GTS, метрики × 100 ↑.',['Метод','ML R@10','ML N@10','Kuai R@10','Kuai N@10'],
        [[label]+[cell(*policy_stats('grpo',ds,'GTS',name,m),scale=100,best=abs(policy_stats('grpo',ds,'GTS',name,m)[0]-maxima[(ds,m)])<1e-12) for ds in ['ML-1M','KuaiRec'] for m in ['recall','ndcg']] for name,label in names3],
        'ML-1M: 481 пользователь; KuaiRec: 1000. У всех строк одни пользователи, цели, пулы и факторы seed=17. Для обучаемых политик — среднее ± SD трёх seed; фиксированные методы детерминированы и вычислены один раз.')
    TABLES['grpo']['groups']={0:'Бейзлайны: статическая выдача и поиск',4:'Бейзлайны: обучаемые политики',7:'GRPO — проверяемое дообучение'}
    TABLES['planning']['groups']={0:'Бейзлайн',1:'Добавляем планирование'}
    TABLES['outcomes']['groups']={0:'Оптимистический бейзлайн',1:'Проверяемые правила обновления'}
    add_table('grpo_effects','GRPO-Recall против контрольных методов: изменение Recall@10, п.п.',['Контроль','ML-1M','KuaiRec'],
        [[label]+[contrast_row('grpo',ds,'GTS','GRPO-R6',name,'recall',100) for ds in ['ML-1M','KuaiRec']] for name,label in [('SFT','SFT: обучение по логам'),('REINFORCE-R6','REINFORCE · Recall'),('Static-dot','iALS: dot'),('Static-cos','iALS: cosine'),('Plan1-cos','Одношаговый выбор'),('PlanK-study','Дерево MCTS')]],
        'Положительное значение означает преимущество GRPO. Интервалы — номинальные 95%, bootstrap по пользователям.')
    calibration=read_csv(S2/'judge_calibration.csv')
    add_table('calibration','Независимые оценщики: ECE ↓ на наблюдавшихся показах.',['Оценщик','GTS: диапазон ECE','LLN: диапазон ECE','Порог 0,05'],
        [[label]+[f"{min(float(r['ece']) for r in calibration if r['model']==name and r['protocol']==proto):.4f}–{max(float(r['ece']) for r in calibration if r['model']==name and r['protocol']==proto):.4f}" for proto in ['GTS','LLN']]+[verdict] for name,label,verdict in [('J0','Регрессия (J0)','Не пройден'),('J1','Небольшая MLP (J1)','Пройден только GTS')]],
        'Диапазон по трём seed. J0 — основной оценщик, J1 — заранее назначенный дополнительный. Заменять J0 на J1 после просмотра результатов нельзя.')
    for proto in ['GTS','LLN']:
        rows=[]
        for code in ['C0','C1','C2','C3','C4']:
            for kind,label in [('static_cos','Без планирования'),('plan1_cos','Одношаговый бонус'),('PlanK-study','Дерево поиска')]:
                rows.append([code,label]+[f"{100*policy_stats('planning','KuaiRec',proto,code+'.'+kind,m)[0]:.4f}" for m in ['recall','ndcg']])
        add_table('planning_full_'+proto,f'Все confidence-схемы и планировщики: KuaiRec/{proto}, n=256.',['Confidence','Планировщик','Recall@10 × 100','nDCG@10 × 100'],rows,
            'Факторы seed=17. C3-bin совпадает с C3; повторов положительных пар в этой истории нет. Значения не следует напрямую сопоставлять с таблицами первой серии: другая выборка пользователей и фиксированный seed факторов.')
    # Audit every printed table from a single machine-readable representation.
    OUT.mkdir(exist_ok=True,parents=True)
    (OUT/'tables.json').write_text(json.dumps(TABLES,ensure_ascii=False,indent=2)+'\n')


def tex_escape(text):
    mapping={'\\':r'\textbackslash{}','&':r'\&','%':r'\%','$':r'\$','#':r'\#','_':r'\_','{':r'\{','}':r'\}','~':r'\textasciitilde{}','^':r'\textasciicircum{}'}
    return ''.join(mapping.get(c,c) for c in text)


def inline(text):
    pattern=re.compile(r'(\$[^$]+\$|\*\*[^*]+\*\*|`[^`]+`)')
    parts=pattern.split(text);result=[]
    for part in parts:
        if part.startswith('$') and part.endswith('$'):result.append(part)
        elif part.startswith('**') and part.endswith('**'):result.append(r'\textbf{'+inline(part[2:-2])+'}')
        elif part.startswith('`') and part.endswith('`'):result.append(r'\texttt{'+tex_escape(part[1:-1])+'}')
        else:result.append(tex_escape(part))
    return ''.join(result)


def table_tex(key):
    t=TABLES[key]
    rows=[r'\begin{table}[H]',r'\centering',r'\caption{'+inline(t['caption'])+'}',r'\label{tab:'+key+'}',
          r'\small\setlength{\tabcolsep}{4pt}\renewcommand{\arraystretch}{1.08}',
          r'\begin{tabularx}{\linewidth}{@{}'+t['align']+'@{}}',r'\toprule',
          ' & '.join(r'\textbf{'+inline(h)+'}' for h in t['headers'])+r' \\',r'\midrule']
    for index,row in enumerate(t['rows']):
        if index in t.get('groups',{}):
            if index:rows.append(r'\midrule')
            rows.append(r'\multicolumn{'+str(len(t['headers']))+r'}{@{}l}{\itshape '+inline(t['groups'][index])+r'} \\')
        rows.append(' & '.join(inline(str(v)) for v in row)+r' \\')
    rows += [r'\bottomrule',r'\end{tabularx}',r'\vspace{3pt}',r'{\footnotesize\raggedright '+inline(t['note'])+r'\par}',r'\end{table}']
    return '\n'.join(rows)


def table_md(key,number):
    t=TABLES[key]
    lines=[f"**Таблица {number}. {t['caption']}**",'', '| '+' | '.join(t['headers'])+' |','| '+' | '.join(['---']*len(t['headers']))+' |']
    for index,row in enumerate(t['rows']):
        if index in t.get('groups',{}):
            lines.append('| **'+t['groups'][index]+'** |'+' |'*(len(t['headers'])-1))
        lines.append('| '+' | '.join(str(v) for v in row)+' |')
    return '\n'.join(lines)+f"\n\n{t['note']}\n"


def main():
    build_tables()
    source=OUT/'manuscript_ru.md';SOURCES.add(source)
    text=source.read_text();keys=re.findall(r'\{\{table:([^}]+)\}\}',text)
    assert len(keys)==len(set(keys)), 'Duplicate table insertion'
    numbers={key:i+1 for i,key in enumerate(keys)}
    assert set(keys)==set(TABLES),set(TABLES)-set(keys)
    md=text
    for key in keys:md=md.replace('{{table:'+key+'}}',table_md(key,numbers[key]))
    md=md.replace('<!--page-->','')
    (OUT/'benchmark_report_ru.md').write_text(md)
    body=[];paragraph=[];in_list=False;math=False
    def flush():
        if paragraph:body.append(inline(' '.join(paragraph))+'\n');paragraph.clear()
    for line in text.splitlines():
        if line.strip()=='$$':
            flush();body.append(r'\[' if not math else r'\]');math=not math;continue
        if math:body.append(line);continue
        if not line.strip():
            flush()
            if in_list:body.append(r'\end{itemize}');in_list=False
            continue
        if line.startswith('# '):continue
        if line=='<!--page-->':flush();body.append(r'\clearpage');continue
        if line.startswith('{{table:'):
            flush();body.append(table_tex(line[8:-2]));continue
        if line.startswith('## '):flush();body.append(r'\section{'+inline(line[3:])+'}');continue
        if line.startswith('### '):flush();body.append(r'\subsection{'+inline(line[4:])+'}');continue
        if line.startswith('- '):
            flush()
            if not in_list:body.append(r'\begin{itemize}');in_list=True
            body.append(r'\item '+inline(line[2:]));continue
        paragraph.append(line)
    flush()
    if in_list:body.append(r'\end{itemize}')
    preamble=(OUT/'preamble.tex').read_text();SOURCES.add(OUT/'preamble.tex')
    (OUT/'benchmark_report_ru.tex').write_text(preamble+'\n'+'\n'.join(body)+'\n\\end{document}\n')
    sources={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(SOURCES)}
    (OUT/'sources.json').write_text(json.dumps({'sources':sources,'generator_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        'confidence_runs':30,'stage2_runs':18,'matched_tree_runs':2,'stage':'validation','tables':len(keys),'ranking_metrics_scale':100,
        'table_dispersion':'sample SD of three seed means, not a confidence interval'},ensure_ascii=False,indent=2)+'\n')
    print(f'Generated {len(keys)} tables from {len(SOURCES)} source files')


if __name__=='__main__':main()
