"""Finite validation batch with persistent per-cell status and two CPU workers."""
from __future__ import annotations
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
import subprocess
import sys
import os
import time
from common import write_json, code_hashes, environment


def main():
    parser=argparse.ArgumentParser();parser.add_argument("--out",required=True)
    args=parser.parse_args();out=Path(args.out);out.mkdir(parents=True,exist_ok=False)
    sources={"ML-1M":"/root/work/mf-mdp-h3/data/ml-1m/ratings.dat",
             "KuaiRec":"/root/work/mf-mdp-h6/data/KuaiRec/data/small_matrix.csv",
             "YAMBDA":"data/public/YAMBDA_pilot.parquet",
             "VK_IP":"data/public/VK_IP_approx_v2.parquet",
             "VK_UP":"data/public/VK_UP_approx_v2.parquet"}
    tasks=[]
    for dataset,path in sources.items():
        for protocol in ["LLN","GTS"]:
            for seed in ([41,97] if dataset in ["ML-1M","KuaiRec"] else [17,41,97]):
                tasks.append({"dataset":dataset,"path":path,"protocol":protocol,"seed":seed,
                              "id":f"{dataset}_{protocol}_{seed}","stage":"queued"})
    write_json(out/"manifest.json",{"stage":"validation","code":code_hashes(),"environment":environment(),"tasks":tasks})
    def run(task):
        command=[sys.executable,"experiments/study/run_confidence.py","--data",task["path"],"--dataset",task["dataset"],
                 "--protocol",task["protocol"],"--seed",str(task["seed"]),"--max-roots","1000","--out",str(out/task["id"])]
        env=dict(os.environ,OPENBLAS_NUM_THREADS="1",OMP_NUM_THREADS="1",MKL_NUM_THREADS="1")
        started=time.monotonic()
        with (out/(task["id"]+".log")).open("w") as log:
            result=subprocess.run(command,stdout=log,stderr=subprocess.STDOUT,env=env)
            if result.returncode==0:
                result=subprocess.run([sys.executable,"experiments/study/verify_confidence.py",str(out/task["id"])],stdout=log,stderr=subprocess.STDOUT,env=env)
        return {**task,"stage":"verified" if result.returncode==0 else "failed","exit_code":result.returncode,"seconds":time.monotonic()-started}
    results=[]
    with ThreadPoolExecutor(max_workers=2) as pool:
        futures={pool.submit(run,task):task for task in tasks}
        for future in as_completed(futures):
            result=future.result();results.append(result)
            write_json(out/"status.json",{"completed":len(results),"total":len(tasks),"results":results})
            print(result,flush=True)
    write_json(out/"exit_status.json",{"status":"completed","verified":sum(r["stage"]=="verified" for r in results),"failed":sum(r["stage"]=="failed" for r in results)})


if __name__=="__main__":main()
