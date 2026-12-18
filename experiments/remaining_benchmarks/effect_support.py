"""Post-hoc count of users contributing to each primary paired contrast."""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--input', type=Path, required=True)
    parser.add_argument('--report', type=Path, required=True)
    args = parser.parse_args()
    choices = json.loads((args.report/'selections.json').read_text())
    results = []
    for condition, choice in choices.items():
        baselines = list(dict.fromkeys(('greedy','plan1_matched',choice['best_static'])))
        samples = []
        for seed in range(3):
            users = {}
            path = args.input/'evaluation'/f'{condition}_test_seed{seed}'/'test_rankings.jsonl'
            with path.open() as handle:
                for line in handle:
                    row = json.loads(line)
                    if row['method'] in ['selected_tree',*baselines]:
                        users.setdefault(row['user'],{})[row['method']] = [row['recall'],row['ndcg']]
            samples.append(users)
        ordered = sorted(samples[0])
        assert all(sorted(sample)==ordered for sample in samples)
        for baseline in baselines:
            delta = np.mean([[[sample[u]['selected_tree'][j]-sample[u][baseline][j]
                              for j in range(2)] for u in ordered] for sample in samples],axis=0)
            for j, metric in enumerate(('recall','ndcg')):
                values = delta[:,j]
                results.append(dict(condition=condition,baseline=baseline,metric=metric,users=len(ordered),
                    nonzero_users=int((np.abs(values)>1e-14).sum()),positive_users=int((values>1e-14).sum()),
                    negative_users=int((values < -1e-14).sum()),difference=float(values.mean())))
    report = dict(scope='Post-hoc descriptive diagnostic; no selections or rankings changed.',
                  source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),contrasts=results)
    (args.report/'effect_support.json').write_text(json.dumps(report,indent=2)+'\n')
    print('Saved',len(results),'aggregate contrasts; no user IDs')


if __name__ == '__main__':
    main()
