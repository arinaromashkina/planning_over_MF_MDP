"""Server-side input identity checks and source snapshot for the finished series."""
from pathlib import Path
import json
import math
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'experiments/archive_comparison'))
from common import sha, write_json
from matched import Prepared
from summarize import write_csv
from train import data_path


def main():
    report = ROOT / 'research/planning_gain'
    report.mkdir(parents=True, exist_ok=True)
    checked = {}
    configs = 0
    numerical = []
    for folder in ('training_20261217', 'planning_20261217'):
        for path in (ROOT / 'outputs' / folder).glob('*/config.json'):
            cfg = json.loads(path.read_text())
            prepared = data_path(cfg['dataset'], cfg['protocol'])
            manifest = prepared / 'manifest.json'
            assert sha(manifest) == cfg['input_manifest_sha256']
            configs += 1
            curve_path = path.parent / 'curve.json'
            if curve_path.exists():
                for row in json.loads(curve_path.read_text()):
                    if 'item_normal_equation_residual' not in row: continue
                    residual = row['item_normal_equation_residual']['max']
                    error = abs(row['independent_loss'] - row['loss'])
                    assert residual < .002 and error < max(1e-6, .003 * abs(row['loss']))
                    numerical.append({'job': path.parent.name, 'epoch': row['epoch'],
                        'max_sampled_residual': residual, 'relative_loss_discrepancy': error / abs(row['loss'])})
            if str(prepared) not in checked:
                entries = json.loads(manifest.read_text())
                for name, digest in entries.items():
                    assert sha(prepared / name) == digest, (prepared, name)
                checked[str(prepared)] = {'manifest_sha256': sha(manifest), 'files': len(entries)}
    assert configs == 64 and len(checked) == 10
    coverage = []
    for path in sorted((ROOT / 'outputs/planning_20261217').glob('*_test_seed0/config.json')):
        cfg = json.loads(path.read_text())
        data = Prepared(data_path(cfg['dataset'], cfg['protocol']))
        pool = set(data.arrays['pool'])
        rows = []
        for user in cfg['users']:
            history, target = data.root(user, 'test')
            target, history = set(target), set(history)
            available = target & (pool - history)
            ideal = lambda n: sum(1 / math.log2(j + 2) for j in range(min(10, n)))
            rows.append({'targets': len(target), 'available': len(available),
                'seen': len(target & history), 'in_pool': len(target & pool),
                'recall_ceiling': min(10, len(available)) / len(target),
                'ndcg_ceiling': ideal(len(available)) / ideal(len(target))})
        total = sum(r['targets'] for r in rows)
        coverage.append({'dataset': cfg['dataset'], 'protocol': cfg['protocol'], 'n_users': len(rows),
            'target_pairs': total,
            **{field + '_pair_fraction': sum(r[field] for r in rows) / total for field in ('seen', 'in_pool', 'available')},
            'users_without_available_target_fraction': sum(r['available'] == 0 for r in rows) / len(rows),
            **{field: sum(r[field] for r in rows) / len(rows) for field in ('recall_ceiling', 'ndcg_ceiling')}})
    write_csv(report / 'coverage.csv', coverage)
    sources = [*sorted((ROOT / 'experiments/planning_gain').glob('*.py')),
               *sorted((ROOT / 'experiments/archive_comparison').glob('*.py')),
               *sorted((ROOT / 'src/mf_mdp').rglob('*.py'))]
    write_json(report / 'source_snapshot.json', {str(p.relative_to(ROOT)): sha(p) for p in sources})
    write_json(report / 'input_audit.json', {'configs_checked': configs, 'prepared_inputs': checked})
    write_json(report / 'numerical_checks.json', {'checkpoints': numerical,
        'max_sampled_residual': max(r['max_sampled_residual'] for r in numerical),
        'max_relative_loss_discrepancy': max(r['relative_loss_discrepancy'] for r in numerical)})
    preflight = json.loads((ROOT / 'outputs/gpu_preflight.json').read_text())
    write_json(report / 'gpu_preflight.json', preflight)
    print('Verified', configs, 'configs and', len(checked), 'complete prepared inputs', flush=True)


if __name__ == '__main__':
    main()
