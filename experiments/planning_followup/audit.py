"""Server audit of complete input manifests, chronology, cold factors and runtime."""
from pathlib import Path
import json
import numpy as np
from shared import ROOT, prepared, factor_path, sha, sources, write_json


def main():
    report=ROOT/'research/planning_followup';report.mkdir(parents=True,exist_ok=True)
    checked={};configs=0;factors={};numerical=[];conditions=set()
    for track in ('expanded','rolling','search'):
        for path in (ROOT/'outputs'/track).glob('*/config.json'):
            cfg=json.loads(path.read_text());condition=cfg['condition'];conditions.add(condition)
            data=prepared(condition);manifest=data/'manifest.json'
            assert cfg['input_manifest_sha256']==sha(manifest)
            configs+=1
            if condition not in checked:
                entries=json.loads(manifest.read_text())
                for name,digest in entries.items():assert sha(data/name)==digest,(data,name)
                checked[condition]={'manifest_sha256':sha(manifest),'n_files':len(entries),
                    'metadata':json.loads((data/'metadata.json').read_text())}
                if condition.endswith(('W1','W2')):
                    times=[np.load(data/(name+'_times.npy')) for name in ('history','valid','test')]
                    cuts=checked[condition]['metadata']['cutoffs']
                    assert max(times[0])<=cuts[0]<min(times[1])<=max(times[1])<=cuts[1]<min(times[2])
                    assert max(times[2])<=cuts[2]
            if 'factor_sha256' in cfg:
                factor=factor_path(condition,cfg['seed'])
                assert sha(factor)==cfg['factor_sha256']
            else:factor=path.parent/'best_factors.npy'
            if str(factor) not in factors:
                V=np.load(factor);pool=np.load(data/'pool.npy')
                cold=np.setdiff1d(np.arange(len(V)),pool)
                max_cold=float(np.abs(V[cold]).max()) if len(cold) else 0.
                assert max_cold<1e-12,(factor,max_cold)
                factors[str(factor)]={'sha256':sha(factor),'cold_items':len(cold),'max_cold_factor':max_cold}
            curve=path.parent/'curve.json'
            if curve.exists():
                for row in json.loads(curve.read_text()):
                    if 'residual' in row:
                        err=abs(row['independent_loss']-row['loss'])
                        assert row['residual']['max']<.002 and err<max(1e-6,.003*abs(row['loss']))
                        numerical.append({'job':path.parent.name,'epoch':row['epoch'],
                            'max_residual':row['residual']['max'],'relative_loss_discrepancy':err/abs(row['loss'])})
    assert configs==64 and len(conditions)==8
    parity=0
    mapping={'static_dot':'static_dot','static_cos':'static_cos','popularity':'popularity','plan1':'plan1_matched'}
    for condition in ('ML-1M_GTS','KuaiRec_GTS'):
        for seed in range(3):
            old=Path('/root/work/mf-mdp-planning-gain/outputs/planning_20261217')/f'{condition}_test_seed{seed}/test/test_rankings.jsonl'
            new=ROOT/'outputs/expanded'/f'{condition}_test_seed{seed}/test_rankings.jsonl'
            current={}
            for line in new.read_text().splitlines():
                row=json.loads(line)
                if row['method'] in mapping.values():current[row['method'],row['user']]=row
            for line in old.read_text().splitlines():
                row=json.loads(line)
                if row['method'] not in mapping:continue
                actual=current[mapping[row['method']],row['user']]
                assert row['ranking']==actual['ranking'] and row['targets']==actual['targets']
                parity+=1
    assert parity==4800
    write_json(report/'input_audit.json',{'configs':configs,'inputs':checked,'factors':factors,'numerical_checks':numerical,
        'prior_series_exact_ranking_parity_rows':parity})
    write_json(report/'source_snapshot.json',sources())
    print('Verified',configs,'configs,',len(conditions),'inputs,',len(factors),'factor files',flush=True)


if __name__=='__main__':main()
