"""Reward-matched deeper search with an exact bounded action kernel."""
import argparse
import json
from pathlib import Path
import time
import numpy as np
from shared import (load, sources, factor_path, sha, write_json, finish_manifest, Recorder,
                    paper_state, rank_methods, one_step, stable_rank, choose_static)
from kernel import State, greedy, beam, mcts

GRID=[{'name':'greedy','family':'greedy','settings':{'width':100}}]
GRID += [{'name':f'beam_{b}','family':'beam','settings':{'beam_width':b,'width':10}} for b in (8,32)]
GRID += [{'name':f'mcts_{w}_{n}','family':'mcts','settings':{'width':w,'simulations':n,'c_uct':.05}}
         for w in (3,10) for n in (256,1024)]


def main():
    p=argparse.ArgumentParser();p.add_argument('--condition',required=True);p.add_argument('--seed',type=int,required=True)
    p.add_argument('--output',type=Path,required=True);p.add_argument('--selection',type=Path);p.add_argument('--smoke-users',type=int)
    args=p.parse_args();out=args.output;out.mkdir(parents=True,exist_ok=False)
    data,choice,V,popularity=load(args.condition,args.seed)
    stage='test' if args.selection else 'valid'
    available=data.arrays[stage+'_users'];n=min(500,len(available))
    users=np.sort(np.random.default_rng(20261218).choice(available,n,replace=False))
    if args.smoke_users:users=users[:args.smoke_users]
    cfg={'condition':args.condition,'seed':args.seed,'stage':stage,'users':users.tolist(),'mf':choice,
        'factor_sha256':sha(factor_path(args.condition,args.seed)),
        'input_manifest_sha256':sha(data.path/'manifest.json'),'sources':sources(),
        'search_pool':'union root top50 dot and top50 matched Plan1; fixed per user',
        'reward':'matched post-dot; eta0, gamma.95, horizon10; standard UCT'}
    if args.selection:
        previous=json.loads((args.selection/'config.json').read_text())
        for name in ('shared.py','kernel.py','run_search.py'):
            key='experiments/planning_followup/'+name
            assert cfg['sources'][key]==previous['sources'][key]
        manifest=json.loads((args.selection/'manifest.json').read_text())
        assert sha(args.selection/'selection.json')==manifest['selection.json']
        chosen=json.loads((args.selection/'selection.json').read_text())
        methods=chosen['methods'];cfg['selection_sha256']=sha(args.selection/'selection.json')
    else:methods=GRID
    write_json(out/'config.json',cfg);write_json(out/'registered_grid.json',methods)
    recorder=Recorder(out,stage);gram=V.T@V;alpha=choice['mf']['alpha'];started=time.monotonic()
    for j,user in enumerate(users):
        history,targets=data.root(int(user),stage)
        state=paper_state(V,history,alpha,choice['mf']['reg'],gram)
        rankings,ids,q,leverage=rank_methods(V,data.arrays['pool'],state,popularity,alpha)
        pool=np.union1d(stable_rank(ids,q,50),stable_rank(ids,one_step(q,leverage,alpha,1+alpha),50))
        assert set(rankings['static_dot'])<=set(pool) and set(rankings['plan1_matched'])<=set(pool)
        W=V[pool];root=State(W@state.P@W.T,W@state.u)
        for name,ranking in rankings.items():recorder.emit(int(user),name,ranking,targets,0.)
        cache={}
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
        if (j+1)%10==0 or args.smoke_users:
            write_json(out/'status.json',{'stage':stage,'users_done':j+1,'users_total':len(users)})
    scores=recorder.close()
    if not args.selection:
        def winner(families):return max((m for m in methods if m['family'] in families),key=lambda m:scores[m['name']]['ndcg'])
        selected_tree=winner(('beam','mcts'))
        retained=[GRID[0]]+[{**winner((family,)),'name':family} for family in ('beam','mcts')]
        retained += [{**selected_tree,'name':'selected_tree'},
            {'name':'greedy_tree_width','family':'greedy','settings':{'width':selected_tree['settings']['width']}}]
        write_json(out/'selection.json',{'methods':retained,'best_static':choose_static(scores),
            'selected_tree_name':selected_tree['name'],'validation_scores':scores,'criterion':'seed0 validation nDCG'})
    write_json(out/'status.json',{'stage':'completed','elapsed_s':time.monotonic()-started})
    finish_manifest(out)


if __name__=='__main__':main()
