"""Sequential GPU fits; reuse audited profile0 and release each condition promptly."""
import json
import argparse
import os
from pathlib import Path
import subprocess
import sys
import time
import shutil
from shared import ROOT,PRIOR,PROFILES,CONDITIONS,sha,write_json,sources,prepared


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--resume',action='store_true');args=parser.parse_args()
    out=ROOT/'outputs/training';out.mkdir(parents=True,exist_ok=args.resume)
    if args.resume:
        history=ROOT/'outputs/failed_attempts'/('training_resume_'+str(time.time_ns()));history.mkdir(parents=True)
        for name in ('registry.json','exit_code'):
            if (out/name).exists():shutil.move(str(out/name),str(history/name))
    write_json(out/'registry.json',{'conditions':CONDITIONS,'profiles':PROFILES,'seeds':[0,1,2],'sources':sources(),
        'protocol_sha256':sha(ROOT/'research/remaining_benchmarks/PROTOCOL.md')})
    env=os.environ.copy();env.update(PYTHONPATH=str(ROOT/'src'),OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1')
    runner=ROOT/'experiments/planning_gain/train.py'
    def run(arguments,name):
        record=out/(name+'.exit.json')
        if record.exists():
            previous=json.loads(record.read_text())
            if previous['exit_code']==0:
                manifest=json.loads((out/name/'manifest.json').read_text())
                for filename,digest in manifest.items():assert sha(out/name/filename)==digest
                print(name,'reused completed job',flush=True)
                return
            destination=ROOT/'outputs/failed_attempts'/name
            destination.mkdir(parents=True,exist_ok=False)
            for path in (out/name,out/(name+'.log'),record):
                if path.exists():shutil.move(str(path),str(destination/path.name))
        start=time.monotonic()
        with (out/(name+'.log')).open('w') as log:
            code=subprocess.call([sys.executable,str(runner),*map(str,arguments)],env=env,stdout=log,stderr=subprocess.STDOUT)
        write_json(out/(name+'.exit.json'),{'job':name,'exit_code':code,'elapsed_s':time.monotonic()-start})
        print(name,code,flush=True)
        if code:
            log=(out/(name+'.log')).read_text()
            previous=ROOT/'outputs/failed_attempts'/name
            if not previous.exists() and 'AssertionError:' in log and 'item_normal_equation_residual' in log:
                print(name,'one unchanged numerical retry',flush=True)
                return run(arguments,name)
            raise RuntimeError(name)
    code=1
    try:
        for condition in CONDITIONS:
            dataset,protocol=condition.rsplit('_',1);candidates=[]
            for profile in PROFILES:
                path=(PRIOR if profile==0 else out)/f'{condition}_profile{profile}'
                if profile:
                    run(['--dataset',dataset,'--protocol',protocol,'--profile',profile,'--output',path],path.name)
                assert json.loads((path/'status.json').read_text())['stage']=='completed'
                manifest=json.loads((path/'manifest.json').read_text())
                for name in ('config.json','selection.json','best_factors.npy'):assert sha(path/name)==manifest[name]
                cfg=json.loads((path/'config.json').read_text());selected=json.loads((path/'selection.json').read_text())
                assert cfg['input_manifest_sha256']==sha(prepared(condition)/'manifest.json')
                candidates.append({'path':str(path),'profile':profile,'mf':cfg['mf'],'epoch':selected['epoch'],
                    'validation_ndcg':selected['metrics']['static_dot']['ndcg'],'factor_sha256':manifest['best_factors.npy'],
                    'input_manifest_sha256':cfg['input_manifest_sha256'],'reused':profile==0})
            choice=max(candidates,key=lambda r:(r['validation_ndcg'],-r['profile'],-r['epoch']))
            write_json(out/(condition+'_selection.json'),{'selected':choice,'candidates':candidates})
            for seed in (1,2):
                path=out/f'{condition}_fit_seed{seed}'
                run(['--dataset',dataset,'--protocol',protocol,'--profile',choice['profile'],'--seed',seed,
                    '--epochs',choice['epoch'],'--fit-only','--output',path],path.name)
        code=0
    finally:(out/'exit_code').write_text(str(code)+'\n')
    raise SystemExit(code)


if __name__=='__main__':main()
