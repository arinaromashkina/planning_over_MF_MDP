"""Persistent queues for frozen-rule replication, rolling fits and deeper search."""
from concurrent.futures import ThreadPoolExecutor,as_completed
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import time
from shared import ROOT, PROFILES, sha, write_json


def main():
    p=argparse.ArgumentParser();p.add_argument('track',choices=('expanded','rolling','search'))
    args=p.parse_args();out=ROOT/'outputs'/args.track;out.mkdir(parents=True,exist_ok=False)
    env=os.environ.copy();env.update(PYTHONPATH=str(ROOT/'src'),OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1')
    def run(script,arguments,name):
        start=time.monotonic()
        with (out/(name+'.log')).open('w') as log:
            code=subprocess.call([sys.executable,str(Path(__file__).with_name(script+'.py')),*map(str,arguments)],
                env=env,stdout=log,stderr=subprocess.STDOUT)
        write_json(out/(name+'.exit.json'),{'job':name,'exit_code':code,'elapsed_s':time.monotonic()-start})
        print(name,code,flush=True)
        if code:raise RuntimeError(name)
    def static(condition):
        valid=out/(condition+'_valid_seed0')
        run('run_static',['--condition',condition,'--seed',0,'--stage','valid','--output',valid],valid.name)
        for seed in range(3):
            target=out/f'{condition}_test_seed{seed}'
            run('run_static',['--condition',condition,'--seed',seed,'--stage','test','--validation',valid,'--output',target],target.name)
    def search(condition):
        valid=out/(condition+'_valid_seed0')
        run('run_search',['--condition',condition,'--seed',0,'--output',valid],valid.name)
        for seed in range(3):
            target=out/f'{condition}_test_seed{seed}'
            run('run_search',['--condition',condition,'--seed',seed,'--selection',valid,'--output',target],target.name)
    code=1
    try:
        if args.track=='rolling':
            run('prepare_rolling',[],'prepare')
            for dataset in ('ML-1M','KuaiRec'):
                for window in ('W1','W2'):
                    condition=dataset+'_'+window;options=[]
                    for profile in range(len(PROFILES)):
                        target=out/f'{condition}_profile{profile}'
                        run('fit',['--condition',condition,'--profile',profile,'--output',target],target.name)
                        cfg=json.loads((target/'config.json').read_text());best=json.loads((target/'selection.json').read_text())
                        options.append({'path':str(target),'profile':profile,'mf':cfg['mf'],'epoch':best['epoch'],
                            'validation_ndcg':best['metrics']['static_dot']['ndcg'],'factor_sha256':sha(target/'best_factors.npy')})
                    choice=max(options,key=lambda r:(r['validation_ndcg'],-r['profile'],-r['epoch']))
                    write_json(out/(condition+'_selection.json'),{'selected':choice,'candidates':options})
                    for seed in (1,2):
                        target=out/f'{condition}_fit_seed{seed}'
                        run('fit',['--condition',condition,'--profile',choice['profile'],'--seed',seed,
                            '--epochs',choice['epoch'],'--fit-only','--output',target],target.name)
                    static(condition)
        else:
            conditions=[d+'_'+p for d in ('ML-1M','KuaiRec') for p in (('LLN','GTS') if args.track=='expanded' else ('GTS',))]
            with ThreadPoolExecutor(max_workers=2) as executor:
                for future in as_completed([executor.submit(static if args.track=='expanded' else search,c) for c in conditions]):
                    future.result()
        code=0
    finally:(out/'exit_code').write_text(str(code)+'\n')
    raise SystemExit(code)


if __name__=='__main__':main()
