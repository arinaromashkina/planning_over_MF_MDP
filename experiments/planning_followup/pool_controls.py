"""Post-hoc static controls on the exact frozen tree pool; no search or selection."""
import json
from pathlib import Path
import numpy as np
from shared import ROOT,load,sources,sha,write_json,finish_manifest,Recorder,paper_state,stable_rank


def main():
    root=ROOT/'outputs/search';out=ROOT/'outputs/pool_controls';out.mkdir(parents=True,exist_ok=False)
    for condition in ('ML-1M_GTS','KuaiRec_GTS'):
        for seed in range(3):
            target=root/f'{condition}_test_seed{seed}';cfg=json.loads((target/'config.json').read_text())
            assert json.loads((target/'status.json').read_text())['stage']=='completed'
            data,choice,V,popularity=load(condition,seed);gram=V.T@V;norm=np.linalg.norm(V,axis=1)
            directory=out/target.name;directory.mkdir()
            write_json(directory/'config.json',{'condition':condition,'seed':seed,'stage':'test','users':cfg['users'],
                'sources':sources(),'search_config_sha256':sha(target/'config.json'),
                'search_rankings_sha256':sha(target/'test_rankings.jsonl'),
                'role':'post-hoc pool-matched static diagnosis; excluded from selection'})
            recorder=Recorder(directory,'test');seen=set()
            for line in (target/'test_rankings.jsonl').read_text().splitlines():
                row=json.loads(line)
                if row['method']!='selected_tree':continue
                user=row['user'];assert user not in seen;seen.add(user)
                pool=np.array(row['search_pool']);assert len(pool)==len(set(pool))
                history,targets=data.root(user,'test');assert sorted(targets)==row['targets']
                state=paper_state(V,history,choice['mf']['alpha'],choice['mf']['reg'],gram)
                assert not set(pool)&set(state.consumed)
                scores={'pool_norm':norm[pool],'pool_popularity':popularity[pool],
                    'pool_cosine':(V[pool]@state.u)/np.maximum(norm[pool]*np.linalg.norm(state.u),1e-30)}
                for name,values in scores.items():
                    recorder.emit(user,name,stable_rank(pool,values,10),targets,0.,search_pool=pool.tolist())
            assert seen==set(cfg['users']);recorder.close()
            write_json(directory/'status.json',{'stage':'completed'});finish_manifest(directory)
    (out/'exit_code').write_text('0\n')


if __name__=='__main__':main()
