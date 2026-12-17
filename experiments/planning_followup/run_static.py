"""Evaluate frozen one-step rules on complete eligible cohorts, without test tuning."""
import argparse
import json
import time
import numpy as np
from shared import (load, sources, sha, write_json, finish_manifest, Recorder,
                    paper_state, rank_methods, choose_static, factor_path)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--condition', required=True)
    p.add_argument('--seed', type=int, required=True)
    p.add_argument('--stage', choices=('valid', 'test'), required=True)
    p.add_argument('--output', type=__import__('pathlib').Path, required=True)
    p.add_argument('--validation', type=__import__('pathlib').Path)
    args = p.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    data, choice, V, popularity = load(args.condition, args.seed)
    users = data.arrays[args.stage+'_users']
    cfg = {'condition': args.condition, 'seed': args.seed, 'stage': args.stage,
        'users': users.tolist(), 'mf': choice, 'factor_sha256': sha(factor_path(args.condition, args.seed)),
        'input_manifest_sha256': sha(data.path/'manifest.json'), 'sources': sources()}
    if args.stage == 'test':
        assert args.validation is not None
        previous = json.loads((args.validation/'config.json').read_text())
        for name in ('shared.py','run_static.py'):
            key = 'experiments/planning_followup/'+name
            assert cfg['sources'][key] == previous['sources'][key]
        cfg['validation_selection_sha256'] = sha(args.validation/'selection.json')
    write_json(args.output/'config.json', cfg)
    gram = V.T @ V
    recorder = Recorder(args.output, args.stage)
    coverage, start = [], time.monotonic()
    for j, user in enumerate(users):
        history, targets = data.root(int(user), args.stage)
        state = paper_state(V, history, choice['mf']['alpha'], choice['mf']['reg'], gram)
        ranking, ids, _, _ = rank_methods(V, data.arrays['pool'], state, popularity, choice['mf']['alpha'])
        allowed = set(ids)
        coverage.append((len(targets), len(set(targets)&allowed)))
        for name, rec in ranking.items():
            assert set(rec) <= allowed and len(rec) == len(set(rec))
            recorder.emit(int(user), name, rec, targets, 0.)
        if (j+1)%100 == 0:
            write_json(args.output/'status.json', {'stage': args.stage, 'users_done': j+1, 'users_total': len(users)})
    scores = recorder.close()
    if args.stage == 'valid':
        write_json(args.output/'selection.json', {'best_static': choose_static(scores), 'criterion': 'seed0 validation nDCG'})
    write_json(args.output/'coverage.json', {'users': len(users),
        'available_target_pair_fraction': sum(b for a,b in coverage)/sum(a for a,b in coverage),
        'zero_available_user_fraction': float(np.mean([b==0 for a,b in coverage])),
        'mean_recall_ceiling': float(np.mean([min(10,b)/a for a,b in coverage]))})
    write_json(args.output/'status.json', {'stage': 'completed', 'elapsed_s': time.monotonic()-start})
    finish_manifest(args.output)


if __name__ == '__main__': main()
