"""Shared adapters for frozen-rule replication and rolling temporal evaluation."""
from pathlib import Path
import json
import sys

import numpy as np
import scipy.sparse as sp

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'experiments/archive_comparison'))
sys.path.insert(0, str(ROOT / 'experiments/planning_gain'))
from common import finish_manifest, paper_state, sha, write_json
from matched import Prepared, Recorder
from mf_mdp.study.metrics import stable_rank
from train import data_path

PRIOR = Path('/root/work/mf-mdp-planning-gain/outputs')
PROFILES = ((48, 40., .1), (64, 5., 1.), (64, 20., 1.), (128, 5., 10.))
CHECKPOINTS = (1, 5, 10, 20, 40, 80)
BASELINES = ('popularity', 'static_dot', 'static_cos')
METHODS = (*BASELINES, 'plan1_unit', 'plan1_matched', 'leverage_only', 'item_norm')


def sources():
    paths = list(Path(__file__).parent.glob('*.py'))
    paths += [ROOT / 'experiments/planning_gain' / n for n in ('backend.py', 'train.py', 'planners.py')]
    paths += [ROOT / 'experiments/archive_comparison' / n for n in ('common.py', 'matched.py')]
    paths += [ROOT / 'src/mf_mdp' / n for n in ('mdp.py', 'study/metrics.py')]
    return {str(p.relative_to(ROOT)): sha(p) for p in paths}


def prepared(condition):
    dataset, split = condition.split('_', 1)
    return data_path(dataset, split) if split in ('LLN', 'GTS') else ROOT / 'data/prepared' / condition


def selection(condition):
    dataset, split = condition.split('_', 1)
    if split in ('LLN', 'GTS'):
        directory = PRIOR / 'planning_20261217' / f'{condition}_selection'
        manifest = json.loads((directory / 'manifest.json').read_text())
        assert sha(directory / 'selection.json') == manifest['selection.json']
        return json.loads((directory / 'selection.json').read_text())['mf']
    path = ROOT / 'outputs/rolling' / f'{condition}_selection.json'
    return json.loads(path.read_text())['selected']


def factor_path(condition, seed):
    choice = selection(condition)
    if seed == 0:
        return Path(choice['path']) / 'best_factors.npy'
    base = PRIOR / 'planning_20261217' if condition.endswith(('LLN', 'GTS')) else ROOT / 'outputs/rolling'
    return base / f'{condition}_fit_seed{seed}/best_factors.npy'


def load(condition, seed):
    data = Prepared(prepared(condition))
    choice = selection(condition)
    path = factor_path(condition, seed)
    manifest = json.loads((path.parent / 'manifest.json').read_text())
    assert sha(path) == manifest[path.name]
    cfg = json.loads((path.parent / 'config.json').read_text())
    assert cfg['input_manifest_sha256'] == sha(data.path / 'manifest.json')
    assert cfg['mf']['seed'] == seed
    if seed: assert cfg['mf']['max_epochs'] == choice['epoch']
    for k in ('factors', 'alpha', 'reg'): assert cfg['mf'][k] == choice['mf'][k]
    if seed == 0: assert sha(path) == choice['factor_sha256']
    V = np.load(path).astype(np.float64)
    train = sp.load_npz(data.path / 'train.npz')
    popularity = np.asarray(train.sum(0)).ravel()
    return data, choice, V, popularity


def one_step(q, leverage, delta, kappa):
    return q + leverage * (kappa - delta*q) / (1 + delta*leverage)


def rank_methods(V, pool, state, popularity, alpha):
    ids = np.setdiff1d(pool, state.consumed)
    W = V[ids]
    q = W @ state.u
    norms = np.linalg.norm(W, axis=1)
    leverage = np.einsum('ij,ij->i', W @ state.P, W)
    scores = {'popularity': popularity[ids], 'static_dot': q,
        'static_cos': q / np.maximum(norms * np.linalg.norm(state.u), 1e-30),
        'plan1_unit': one_step(q, leverage, 1., 1.),
        'plan1_matched': one_step(q, leverage, alpha, 1+alpha),
        'leverage_only': leverage, 'item_norm': norms}
    return {name: stable_rank(ids, value, 10) for name, value in scores.items()}, ids, q, leverage


def choose_static(scores):
    return max(BASELINES, key=lambda name: scores[name]['ndcg'])
