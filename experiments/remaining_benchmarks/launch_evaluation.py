"""Wait for each selected MF, then freeze search and evaluate three seeds."""
from concurrent.futures import ThreadPoolExecutor,as_completed
import os
import argparse
import json
from pathlib import Path
import subprocess
import sys
import time
import shutil
from shared import ROOT,CONDITIONS,write_json,sources,sha


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--resume',action='store_true');args=parser.parse_args()
    out=ROOT/'outputs/evaluation';out.mkdir(parents=True,exist_ok=args.resume);training=ROOT/'outputs/training'
    if args.resume:
        history=ROOT/'outputs/failed_attempts'/('evaluation_resume_'+str(time.time_ns()));history.mkdir(parents=True)
        for name in ('registry.json','exit_code'):
            if (out/name).exists():shutil.move(str(out/name),str(history/name))
    write_json(out/'registry.json',{'conditions':CONDITIONS,'validation_users':1000,'test_users':2000,
        'factor_seeds':[0,1,2],'sources':sources(),'protocol_sha256':sha(ROOT/'research/remaining_benchmarks/PROTOCOL.md')})
    env=os.environ.copy();env.update(PYTHONPATH=str(ROOT/'src'),OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1')
    def run(arguments,name):
        record=out/(name+'.exit.json')
        if record.exists():
            previous=json.loads(record.read_text());assert previous['exit_code']==0,previous
            for filename,digest in json.loads((out/name/'manifest.json').read_text()).items():
                assert sha(out/name/filename)==digest
            print(name,'reused completed job',flush=True)
            return
        start=time.monotonic()
        with (out/(name+'.log')).open('w') as log:
            code=subprocess.call([sys.executable,str(Path(__file__).with_name('run.py')),*map(str,arguments)],
                env=env,stdout=log,stderr=subprocess.STDOUT)
        write_json(out/(name+'.exit.json'),{'job':name,'exit_code':code,'elapsed_s':time.monotonic()-start})
        print(name,code,flush=True)
        if code:raise RuntimeError(name)
    def wait(path):
        while not path.exists():
            marker=training/'exit_code'
            if marker.exists():raise RuntimeError('Training finished without '+path.name)
            time.sleep(10)
    def condition(name):
        wait(training/(name+'_selection.json'))
        valid=out/(name+'_valid_seed0')
        run(['--condition',name,'--seed',0,'--output',valid],valid.name)
        for seed in range(3):
            if seed:
                record=training/f'{name}_fit_seed{seed}.exit.json';wait(record)
                assert json.loads(record.read_text())['exit_code']==0
            target=out/f'{name}_test_seed{seed}'
            run(['--condition',name,'--seed',seed,'--selection',valid,'--output',target],target.name)
    code=1
    try:
        with ThreadPoolExecutor(max_workers=6) as executor:
            for future in as_completed([executor.submit(condition,name) for name in CONDITIONS]):future.result()
        code=0
    finally:(out/'exit_code').write_text(str(code)+'\n')
    raise SystemExit(code)


if __name__=='__main__':main()
