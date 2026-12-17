"""Server-side input identity checks and source snapshot for the finished series."""
from pathlib import Path
import json
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'experiments/archive_comparison'))
from common import sha, write_json
from train import data_path


def main():
    report = ROOT / 'research/planning_gain'
    report.mkdir(parents=True, exist_ok=True)
    checked = {}
    configs = 0
    for folder in ('training_20261217', 'planning_20261217'):
        for path in (ROOT / 'outputs' / folder).glob('*/config.json'):
            cfg = json.loads(path.read_text())
            prepared = data_path(cfg['dataset'], cfg['protocol'])
            manifest = prepared / 'manifest.json'
            assert sha(manifest) == cfg['input_manifest_sha256']
            configs += 1
            if str(prepared) not in checked:
                entries = json.loads(manifest.read_text())
                for name, digest in entries.items():
                    assert sha(prepared / name) == digest, (prepared, name)
                checked[str(prepared)] = {'manifest_sha256': sha(manifest), 'files': len(entries)}
    assert configs == 64 and len(checked) == 10
    sources = [*sorted((ROOT / 'experiments/planning_gain').glob('*.py')),
               *sorted((ROOT / 'experiments/archive_comparison').glob('*.py')),
               *sorted((ROOT / 'src/mf_mdp').rglob('*.py'))]
    write_json(report / 'source_snapshot.json', {str(p.relative_to(ROOT)): sha(p) for p in sources})
    write_json(report / 'input_audit.json', {'configs_checked': configs, 'prepared_inputs': checked})
    preflight = json.loads((ROOT / 'outputs/gpu_preflight.json').read_text())
    write_json(report / 'gpu_preflight.json', preflight)
    print('Verified', configs, 'configs and', len(checked), 'complete prepared inputs', flush=True)


if __name__ == '__main__':
    main()
