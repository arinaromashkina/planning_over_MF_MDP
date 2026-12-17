"""Frozen-data adapters for the three remaining large benchmarks."""
from pathlib import Path
import json
import sys
import numpy as np
import scipy.sparse as sp

ROOT=Path(__file__).resolve().parents[2]
for directory in ('archive_comparison','planning_gain','planning_followup'):
    sys.path.insert(0,str(ROOT/'experiments'/directory))
from common import sha,write_json,finish_manifest,paper_state
from matched import Prepared,Recorder
from train import data_path,users_for
from mf_mdp.study.metrics import stable_rank
from kernel import State,greedy,beam,mcts

CONDITIONS=tuple(d+'_'+p for d in ('YAMBDA','VK_UP','VK_IP') for p in ('LLN','GTS'))
PROFILES=(0,1,2,5)
PRIOR=Path('/root/work/mf-mdp-planning-gain/outputs/training_20261217')
STATIC=('popularity','static_dot','static_cos','item_norm','leverage_only','pool_norm','pool_popularity','pool_cosine')
GRID=[{'name':'greedy','family':'greedy','settings':{'width':100}}]
GRID += [{'name':f'beam_{b}','family':'beam','settings':{'beam_width':b,'width':10}} for b in (8,32)]
GRID += [{'name':f'mcts_{w}_{n}','family':'mcts','settings':{'width':w,'simulations':n,'c_uct':.05}}
         for w in (3,10) for n in (256,1024)]


def sources():
    paths=list(Path(__file__).parent.glob('*.py'))
    paths += [ROOT/'experiments/planning_followup/kernel.py']
    paths += [ROOT/'experiments/planning_gain'/n for n in ('train.py','backend.py')]
    paths += [ROOT/'experiments/archive_comparison'/n for n in ('common.py','matched.py')]
    paths += [ROOT/'src/mf_mdp'/n for n in ('mdp.py','study/metrics.py')]
    return {str(p.relative_to(ROOT)):sha(p) for p in paths}


def prepared(condition):
    dataset,protocol=condition.rsplit('_',1)
    return data_path(dataset,protocol)


def selection(condition):
    return json.loads((ROOT/'outputs/training'/f'{condition}_selection.json').read_text())['selected']


def factor_path(condition,seed):
    if seed==0:return Path(selection(condition)['path'])/'best_factors.npy'
    return ROOT/'outputs/training'/f'{condition}_fit_seed{seed}/best_factors.npy'


def load(condition,seed):
    choice=selection(condition);data=Prepared(prepared(condition));path=factor_path(condition,seed)
    manifest=json.loads((path.parent/'manifest.json').read_text());cfg=json.loads((path.parent/'config.json').read_text())
    assert sha(path)==manifest[path.name]
    assert cfg['input_manifest_sha256']==sha(data.path/'manifest.json')
    assert cfg['mf']['seed']==seed
    for k in ('factors','alpha','reg'):assert cfg['mf'][k]==choice['mf'][k]
    if seed:assert cfg['mf']['max_epochs']==choice['epoch']
    else:assert sha(path)==choice['factor_sha256']
    V=np.load(path).astype(np.float64)
    train=sp.load_npz(data.path/'train.npz');popularity=np.asarray(train.sum(0)).ravel()
    return data,choice,V,popularity


def cohort(data,stage):
    if stage=='valid':return users_for(data,'valid',1000)
    available=data.arrays['test_users']
    return np.sort(np.random.default_rng(20261219).choice(available,min(2000,len(available)),replace=False))


def rankings(V,pool,state,popularity,alpha):
    ids=np.setdiff1d(pool,state.consumed);W=V[ids]
    q=W@state.u;norm=np.linalg.norm(W,axis=1);leverage=np.einsum('ij,ij->i',W@state.P,W)
    post=q+leverage*(1+alpha-alpha*q)/(1+alpha*leverage)
    scores={'popularity':popularity[ids],'static_dot':q,
        'static_cos':q/np.maximum(norm*np.linalg.norm(state.u),1e-30),
        'plan1_unit':q+leverage*(1-q)/(1+leverage),'plan1_matched':post,
        'item_norm':norm,'leverage_only':leverage}
    result={name:stable_rank(ids,s,10) for name,s in scores.items()}
    search_pool=np.union1d(stable_rank(ids,q,50),stable_rank(ids,post,50))
    mask=np.isin(ids,search_pool)
    for name,key in (('pool_norm','item_norm'),('pool_popularity','popularity'),('pool_cosine','static_cos')):
        result[name]=stable_rank(ids[mask],scores[key][mask],10)
    assert set(result['static_dot'])<=set(search_pool) and set(result['plan1_matched'])<=set(search_pool)
    return result,ids,search_pool
