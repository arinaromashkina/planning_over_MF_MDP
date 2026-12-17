"""Independent retrieval verification and paired-user inference for all tracks."""
import argparse
from collections import defaultdict
import csv
import json
import math
from pathlib import Path
import sys
import numpy as np

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'experiments/archive_comparison'))
from common import sha,write_json


def read(p):return json.loads(p.read_text())

def write_csv(p,rows):
    if not rows:return
    with p.open('w') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)


def main():
    p=argparse.ArgumentParser();p.add_argument('--input',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True);p.add_argument('--partial',action='store_true')
    args=p.parse_args();out=args.output;out.mkdir(parents=True,exist_ok=True)
    proof={'partial':args.partial,'hashes':0,'ranking_rows':0,'source_records':0,'jobs':{}}
    samples={};choices={};seeds=[];curves=[];diagnostics=[]
    runtime_prefix='experiments/planning_followup/'
    def verify(path,files):
        assert read(path/'status.json')['stage']=='completed'
        cfg=read(path/'config.json')
        for name in files:
            assert cfg['sources'][name]==sha(ROOT/name),(path,name)
            proof['source_records']+=1
        for mpath in [path/'manifest.json',*path.glob('*/manifest.json')]:
            for name,digest in read(mpath).items():
                target=mpath.parent/name
                if target.exists():
                    assert sha(target)==digest,target
                    proof['hashes']+=1
                else:assert name.endswith('.npy'),target
        results={}
        for filename in [*path.glob('*_rankings.jsonl'),*path.glob('*/*_rankings.jsonl')]:
            stage=filename.name.removesuffix('_rankings.jsonl')
            groups=defaultdict(list);unique=set()
            for line in filename.read_text().splitlines():
                r=json.loads(line);key=r['method'],r['user'];assert key not in unique;unique.add(key)
                ranking,target=r['ranking'],set(r['targets'])
                assert target and len(ranking)==len(set(ranking)) and len(ranking)<=10
                recall=len(set(ranking)&target)/len(target)
                dcg=sum(1/math.log2(j+2) for j,i in enumerate(ranking) if i in target)
                ideal=sum(1/math.log2(j+2) for j in range(min(10,len(target))))
                assert abs(r['recall']-recall)<1e-12 and abs(r['ndcg']-dcg/ideal)<1e-12
                if 'search_pool' in r:assert set(ranking)<=set(r['search_pool'])
                groups[r['method']].append(r);proof['ranking_rows']+=1
            cohort=None;metrics=read(filename.parent/(stage+'_metrics.json'))
            assert set(groups)==set(metrics)
            for method,rows in groups.items():
                current={r['user']:r['targets'] for r in rows}
                if cohort is None:cohort=current
                assert current==cohort and set(current)==set(cfg['users'])
                assert len(rows)==metrics[method]['n_users']
                for metric in ('recall','ndcg'):
                    assert abs(np.mean([r[metric] for r in rows])-metrics[method][metric])<1e-12
            if filename.parent==path:results=groups
        return cfg,results
    for track,expected in (('expanded',16),('rolling',41),('search',8)):
        root=args.input/track;exits=list(root.glob('*.exit.json'));proof['jobs'][track]=len(exits)
        if not args.partial:
            assert len(exits)==expected and (root/'exit_code').read_text().strip()=='0'
        for exit_path in sorted(exits):
            record=read(exit_path);assert record['exit_code']==0,record
            if record['job']=='prepare':continue
            path=root/record['job']
            is_fit='_profile' in path.name or '_fit_seed' in path.name
            required=['shared.py']+(['fit.py'] if is_fit else ['kernel.py','run_search.py'] if track=='search' else ['run_static.py'])
            files=[runtime_prefix+n for n in required]
            files+=['experiments/archive_comparison/common.py','src/mf_mdp/mdp.py','src/mf_mdp/study/metrics.py']
            if is_fit:files+=['experiments/planning_gain/backend.py','experiments/planning_gain/train.py']
            cfg,groups=verify(path,files)
            condition=cfg['condition']
            if is_fit:
                curve=read(path/'curve.json')
                if not cfg['fit_only']:
                    best=max(curve,key=lambda r:r['metrics']['static_dot']['ndcg'])
                    assert best==read(path/'selection.json')
                    for row in curve:
                        assert row['metrics']==read(path/f"epoch{row['epoch']}/valid_metrics.json")
                        curves.append({'condition':condition,'profile':cfg['profile'],'epoch':row['epoch'],
                            'loss':row['loss'],'validation_ndcg':row['metrics']['static_dot']['ndcg']})
                continue
            if cfg['stage']=='valid':
                selected=read(path/'selection.json');scores=read(path/'valid_metrics.json')
                ordinary=max(('popularity','static_dot','static_cos'),key=lambda m:scores[m]['ndcg'])
                assert selected['best_static']==ordinary
                if track=='search':
                    assert selected['validation_scores']==scores
                    grid=read(path/'registered_grid.json')
                    winner=max((m for m in grid if m['family'] in ('beam','mcts')),key=lambda m:scores[m['name']]['ndcg'])
                    assert selected['selected_tree_name']==winner['name']
                    for family in ('beam','mcts'):
                        best=max((m for m in grid if m['family']==family),key=lambda m:scores[m['name']]['ndcg'])
                        actual=next(m for m in selected['methods'] if m['name']==family)
                        assert actual=={**best,'name':family}
                choices[track,condition]=selected
            else:
                valid=root/f'{condition}_valid_seed0'
                key='selection_sha256' if track=='search' else 'validation_selection_sha256'
                assert cfg[key]==sha(valid/'selection.json')
                samples[track,condition,cfg['seed']]=groups
                for method,rows in groups.items():
                    seeds.append({'track':track,'condition':condition,'seed':cfg['seed'],'method':method,'n_users':len(rows),
                        **{metric:float(np.mean([r[metric] for r in rows])) for metric in ('recall','ndcg','latency_s')}})
                if track=='search':
                    tree={r['user']:r for r in groups['selected_tree']}
                    selected=read(valid/'selection.json')
                    family=next(m['family'] for m in selected['methods'] if m['name']=='selected_tree')
                    for r in groups[family]:assert r['ranking']==tree[r['user']]['ranking']
                    for base in ('plan1_matched','greedy_tree_width'):
                        pairs=[(tree[r['user']],r) for r in groups[base]]
                        diagnostics.append({'condition':condition,'seed':cfg['seed'],'baseline':base,
                            'same_set_fraction':np.mean([set(a['ranking'])==set(b['ranking']) for a,b in pairs]),
                            'same_order_fraction':np.mean([a['ranking']==b['ranking'] for a,b in pairs]),
                            'searched_length':np.mean([a['tree']['searched_length'] for a,b in pairs]),
                            'tail_length':np.mean([a['tree']['tail_length'] for a,b in pairs]),
                            'mean_objective_gain':np.mean([a['tree']['objective']-b['tree']['objective'] for a,b in pairs]) if base=='greedy_tree_width' else None,
                            'positive_objective_gain_fraction':np.mean([a['tree']['objective']>b['tree']['objective']+1e-10 for a,b in pairs]) if base=='greedy_tree_width' else None})
        if track=='rolling':
            for path in root.glob('*_selection.json'):
                record=read(path)
                assert record['selected']==max(record['candidates'],key=lambda r:(r['validation_ndcg'],-r['profile'],-r['epoch']))
                for candidate in record['candidates']:
                    fit=root/Path(candidate['path']).name
                    actual=read(fit/'selection.json')
                    assert candidate['epoch']==actual['epoch']
                    assert candidate['validation_ndcg']==actual['metrics']['static_dot']['ndcg']
    control_root=args.input/'pool_controls'
    if not args.partial:assert (control_root/'exit_code').read_text().strip()=='0'
    controls_done=0
    for path in sorted(control_root.glob('*_test_seed*')):
        if not (path/'manifest.json').exists():continue
        cfg,groups=verify(path,[runtime_prefix+'shared.py',runtime_prefix+'pool_controls.py'])
        search=args.input/'search'/path.name
        assert cfg['search_config_sha256']==sha(search/'config.json')
        assert cfg['search_rankings_sha256']==sha(search/'test_rankings.jsonl')
        key='search',cfg['condition'],cfg['seed']
        assert key in samples and not set(groups)&set(samples[key])
        samples[key].update(groups);controls_done+=1
        for method,rows in groups.items():
            seeds.append({'track':'search','condition':cfg['condition'],'seed':cfg['seed'],'method':method,'n_users':len(rows),
                **{metric:float(np.mean([r[metric] for r in rows])) for metric in ('recall','ndcg','latency_s')}})
    proof['pool_control_jobs']=controls_done
    if not args.partial:assert len(samples)==30 and len(choices)==10 and len(seeds)==258 and controls_done==6
    # Verify identical user/target pairs across seeds, and shared baselines across tracks.
    cohorts={}
    for (track,condition,seed),groups in samples.items():
        for method,rows in groups.items():
            cohort={r['user']:r['targets'] for r in rows}
            key=track,condition
            if key not in cohorts:cohorts[key]=cohort
            assert cohort==cohorts[key]
        if track=='search' and ('expanded',condition,seed) in samples:
            for method in ('popularity','static_dot','static_cos','plan1_unit','plan1_matched','leverage_only','item_norm'):
                reference={r['user']:r for r in samples['expanded',condition,seed][method]}
                for row in groups[method]:
                    old=reference[row['user']]
                    assert row['ranking']==old['ranking'] and row['targets']==old['targets']
    grouped=defaultdict(list)
    for row in seeds:grouped[row['track'],row['condition'],row['method']].append(row)
    aggregate=[]
    for key,rows in grouped.items():
        if not args.partial:assert sorted(r['seed'] for r in rows)==[0,1,2]
        aggregate.append({'track':key[0],'condition':key[1],'method':key[2],'n_users':rows[0]['n_users'],'n_seeds':len(rows),
            **{name:value for metric in ('recall','ndcg','latency_s') for name,value in
            ((metric,float(np.mean([r[metric] for r in rows]))),
             (metric+'_sd',float(np.std([r[metric] for r in rows],ddof=1)) if len(rows)>1 else None))}})
    paired=[]
    for (track,condition),choice in choices.items():
        if not all((track,condition,seed) in samples for seed in range(3)):continue
        comparisons=[('plan1_matched',m) for m in ('static_dot',choice['best_static'],'plan1_unit','leverage_only','item_norm')]
        if track=='search':comparisons += [('selected_tree',m) for m in ('plan1_matched','greedy_tree_width','static_dot',choice['best_static'],'item_norm','leverage_only')]
        if track=='search' and all('pool_norm' in samples[track,condition,s] for s in range(3)):
            comparisons += [('selected_tree',m) for m in ('pool_norm','pool_popularity','pool_cosine')]
        for first,second in dict.fromkeys(comparisons):
            arrays=[]
            for seed in range(3):
                groups=samples[track,condition,seed]
                a={r['user']:r for r in groups[first]};b={r['user']:r for r in groups[second]};users=sorted(a)
                arrays.append([[a[u][m]-b[u][m] for m in ('recall','ndcg')] for u in users])
            delta=np.mean(arrays,axis=0);rng=np.random.default_rng(20261218);boot=[]
            for _ in range(40):
                indices=rng.integers(len(users),size=(250,len(users)))
                boot.append(delta[indices].mean(axis=1))
            interval=np.quantile(np.concatenate(boot),[.025,.975],axis=0)
            for j,metric in enumerate(('recall','ndcg')):
                paired.append({'track':track,'condition':condition,'method':first,'baseline':second,'metric':metric,
                    'difference':float(delta[:,j].mean()),'ci95_low':float(interval[0,j]),'ci95_high':float(interval[1,j]),
                    'unit':'seed-averaged users; paired bootstrap10000; exploratory'})
    for name,rows in (('aggregate.csv',aggregate),('per_seed.csv',seeds),('paired.csv',paired),
                      ('curves.csv',curves),('tree_diagnostics.csv',diagnostics)):
        write_csv(out/name,rows)
    write_json(out/'selections.json',{'/'.join(k):v for k,v in choices.items()})
    proof.update(test_jobs=len(samples),summarizer_sha256=sha(__file__))
    write_json(out/'verification.json',proof);print(json.dumps(proof,indent=2))


if __name__=='__main__':main()
