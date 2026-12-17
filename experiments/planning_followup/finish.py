"""Wait for all registered jobs, then audit and build a complete report."""
import os
from pathlib import Path
import subprocess
import sys
import time
import json
ROOT=Path(__file__).resolve().parents[2]


def main():
    out=ROOT/'outputs/reporting';out.mkdir(parents=True,exist_ok=False)
    env=os.environ.copy();env.update(PYTHONPATH=str(ROOT/'src'),OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1')
    code=1
    try:
        for track in ('expanded','rolling','search'):
            marker=ROOT/'outputs'/track/'exit_code'
            while not marker.exists():time.sleep(10)
            assert marker.read_text().strip()=='0',track
        for name,args in [('pool_controls',[]),('audit',[]),('summarize',['--input','outputs','--output','research/planning_followup']),
                          ('render',['--report','research/planning_followup'])]:
            start=time.monotonic()
            with (out/(name+'.log')).open('w') as log:
                rc=subprocess.call([sys.executable,str(Path(__file__).with_name(name+'.py')),*args],cwd=ROOT,env=env,
                    stdout=log,stderr=subprocess.STDOUT)
            record={'job':name,'exit_code':rc,'elapsed_s':time.monotonic()-start}
            (out/(name+'.exit.json')).write_text(json.dumps(record,indent=2)+'\n');print(record,flush=True)
            assert rc==0,name
        code=0
    finally:(out/'exit_code').write_text(str(code)+'\n')
    raise SystemExit(code)


if __name__=='__main__':main()
