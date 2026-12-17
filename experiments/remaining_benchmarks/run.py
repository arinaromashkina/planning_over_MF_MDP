"""Matched baseline, one-step, greedy and tree comparisons on large benchmarks."""
import argparse
import json
from pathlib import Path
import time
import numpy as np
from shared import (load,cohort,sources,factor_path,selection,sha,write_json,finish_manifest,
    Recorder,paper_state,rankings,STATIC,GRID,State,greedy,beam,mcts)


def main():
    p=argparse.ArgumentParser();p.add_argument('--condition',required=True);p.add_argument('--seed',type=int,required=True)
    p.add_argument('--output',type=Path,required=True);p.add_argument('--selection',type=Path);p.add_argument('--smoke-users',type=int)
    args=p.parse_args();out=args.output;out.mkdir(parents=True,exist_ok=False)
    data,choice,V,popularity=load(args.condition,args.seed)
    stage='test' if args.selection else 'valid';users=cohort(data,stage)
    if args.smoke_users:users=users[:args.smoke_users]
    cfg={'condition':args.condition,'seed':args.seed,'stage':stage,'users':users.tolist(),'mf':choice,
        'factor_sha256':sha(factor_path(args.condition,args.seed)),
        'input_manifest_sha256':sha(data.path/'manifest.json'),'sources':sources(),
        'protocol_sha256':sha(Path(__file__).resolve().parents[2]/'research/remaining_benchmarks/PROTOCOL.md')}
    if args.selection:
        previous=json.loads((args.selection/'config.json').read_text())
        for name in ('experiments/remaining_benchmarks/shared.py','experiments/remaining_benchmarks/run.py',
                     'experiments/planning_followup/kernel.py'):
            assert cfg['sources'][name]==previous['sources'][name]
        manifest=json.loads((args.selection/'manifest.json').read_text())
        assert sha(args.selection/'selection.json')==manifest['selection.json']
        chosen=json.loads((args.selection/'selection.json').read_text());methods=chosen['methods']
        cfg['selection_sha256']=sha(args.selection/'selection.json')
    else:methods=GRID
    write_json(out/'config.json',cfg);write_json(out/'registered_grid.json',methods)
    recorder=Recorder(out,stage);gram=V.T@V;alpha=choice['mf']['alpha'];started=time.monotonic();coverage=[]
    for j,user in enumerate(users):
        history,targets=data.root(int(user),stage)
        state=paper_state(V,history,alpha,choice['mf']['reg'],gram)
        base,ids,pool=rankings(V,data.arrays['pool'],state,popularity,alpha)
        available=set(targets)&set(ids);selected=set(targets)&set(pool)
        coverage.append({'targets':len(targets),'available':len(available),'search':len(selected),
            'seen':len(set(targets)&set(state.consumed)),'recall_ceiling':min(10,len(available))/len(targets)})
        for name,ranking in base.items():
            assert len(ranking)==len(set(ranking)) and not set(ranking)&set(state.consumed)
            recorder.emit(int(user),name,ranking,targets,0.,search_pool=pool.tolist() if name.startswith('pool_') else None)
        W=V[pool];root=State(W@state.P@W.T,W@state.u);cache={}
        for method in methods:
            signature=json.dumps({k:v for k,v in method.items() if k!='name'},sort_keys=True)
            if signature not in cache:
                start=time.perf_counter();family=method['family'];settings=method['settings']
                if family=='greedy':
                    local,value=greedy(root,alpha,**settings);diag={'objective':value,'searched_length':0,'tail_length':len(local)}
                else:local,diag=({'beam':beam,'mcts':mcts}[family])(root,alpha,**settings)
                ranking=pool[local].tolist()
                assert len(ranking)==len(set(ranking)) and not set(ranking)&set(state.consumed)
                cache[signature]=(ranking,diag,time.perf_counter()-start)
            ranking,diag,elapsed=cache[signature]
            recorder.emit(int(user),method['name'],ranking,targets,elapsed,tree=diag,search_pool=pool.tolist())
        if (j+1)%25==0 or args.smoke_users:
            write_json(out/'status.json',{'stage':stage,'users_done':j+1,'users_total':len(users)})
    scores=recorder.close()
    if not args.selection:
        def winner(families):return max((m for m in methods if m['family'] in families),key=lambda m:scores[m['name']]['ndcg'])
        best=winner(('beam','mcts'))
        retained=[GRID[0]]+[{**winner((family,)),'name':family} for family in ('beam','mcts')]
        retained += [{**best,'name':'selected_tree'},
            {'name':'greedy_tree_width','family':'greedy','settings':{'width':best['settings']['width']}}]
        write_json(out/'selection.json',{'methods':retained,'best_static':max(STATIC,key=lambda m:scores[m]['ndcg']),
            'selected_tree_name':best['name'],'validation_scores':scores,'criterion':'seed0 validation nDCG'})
    total=sum(r['targets'] for r in coverage)
    write_json(out/'coverage.json',{'n_users':len(users),'target_pairs':total,
        **{name+'_pair_fraction':sum(r[name] for r in coverage)/total for name in ('available','seen','search')},
        'users_without_available_target':sum(r['available']==0 for r in coverage)/len(users),
        'mean_recall_ceiling':float(np.mean([r['recall_ceiling'] for r in coverage]))})
    write_json(out/'status.json',{'stage':'completed','elapsed_s':time.monotonic()-started})
    finish_manifest(out)


if __name__=='__main__':main()
