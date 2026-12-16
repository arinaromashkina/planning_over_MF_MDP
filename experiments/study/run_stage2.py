"""Finite, persistent validation queue with frozen sources and checked child exits."""
from __future__ import annotations

import argparse
import fcntl
import json
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import time

from common import sha, write_json


def build_jobs(root: Path, out: Path, config: dict) -> list[dict]:
    data = {"ML-1M": "/root/work/mf-mdp-h3/data/ml-1m/ratings.dat",
            "KuaiRec": "/root/work/mf-mdp-h6/data/KuaiRec/data/small_matrix.csv"}
    factors = root/"outputs/study/pilot_20261215T210158Z"
    jobs = []
    for seed in config["seeds"]:
        for protocol, dataset in zip(config["world_protocols"], config["grpo_datasets"]):
            wid = f"world_KuaiRec_{protocol}_{seed}"
            f = str(factors/f"KuaiRec_{protocol}_17/factors.npz")
            jobs.append({"id":wid,"runner":"run_world_v2.py","verify":"verify_world.py","depends":[],
                         "args":["--data",data["KuaiRec"],"--dataset","KuaiRec","--protocol",protocol,"--factors",f,
                                 "--max-users",str(config["world_max_users"]),"--max-events",str(config["world_max_events"]),
                                 "--epochs",str(config["world_epochs"]),"--seed",str(seed)]})
            jobs.append({"id":f"grpo_{dataset}_GTS_{seed}","runner":"run_grpo.py","verify":"verify_confidence.py","depends":[],
                         "args":["--data",data[dataset],"--dataset",dataset,"--protocol","GTS",
                                 "--factors",str(factors/f"{dataset}_GTS_17/factors.npz"),"--seed",str(seed),
                                 "--collections",str(config["grpo_collections"]),
                                 "--max-train-roots",str(config["grpo_max_train_roots"]),"--max-valid-roots",str(config["grpo_max_valid_roots"])]})
            jobs.append({"id":f"planning_KuaiRec_{protocol}_{seed}","runner":"run_planning.py","verify":"verify_confidence.py","depends":[wid],
                         "args":["--data",data["KuaiRec"],"--dataset","KuaiRec","--protocol",protocol,"--factors",f,
                                 "--response",str(out/wid/"X1.pt"),"--max-roots",str(config["planning_max_roots"]),"--seed",str(seed)]})
    return jobs


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--config",default="configs/study/stage2.json")
    parser.add_argument("--out",required=True)
    parser.add_argument("--resume",action="store_true")
    args=parser.parse_args(); root=Path.cwd().resolve(); out=Path(args.out).resolve()
    if not args.resume: out.mkdir(parents=True,exist_ok=False)
    lock=(out/"queue.lock").open("a")
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    if args.resume:
        plan=json.loads((out/"plan.json").read_text())
    else:
        cfg=json.loads(Path(args.config).read_text()); assert not cfg["test_access"]
        source=out/"source"
        for folder in ["src","experiments/study","configs/study"]:
            shutil.copytree(root/folder,source/folder,ignore=shutil.ignore_patterns("__pycache__","*.pyc"))
        hashes={str(p.relative_to(source)):sha(p) for p in source.rglob("*") if p.is_file()}
        plan={"config":cfg,"jobs":build_jobs(root,out,cfg),"source_hashes":hashes,"created_at":time.time()}
        write_json(out/"plan.json",plan)
    source=out/"source"
    for name,digest in plan["source_hashes"].items():
        if sha(source/name)!=digest: raise RuntimeError(f"Frozen source changed: {name}")
    env=os.environ.copy()
    env.update(PYTHONPATH=f"{root/'deps'}:{source/'src'}",OPENBLAS_NUM_THREADS="1",OMP_NUM_THREADS="1",MKL_NUM_THREADS="1",PYTHONUNBUFFERED="1")
    results={}; started=time.time(); current=None
    def interrupted(signum,frame):
        if current is not None and current.poll() is None: os.killpg(current.pid,signal.SIGTERM)
        write_json(out/"status.json",{"stage":"interrupted","signal":signum,"results":results,"updated_at":time.time()})
        raise SystemExit(128+signum)
    signal.signal(signal.SIGTERM,interrupted); signal.signal(signal.SIGINT,interrupted)
    def status(job,stage,**extra):
        write_json(out/"status.json",{"stage":stage,"current":job,"completed":sum(v["stage"]=="verified" for v in results.values()),
                   "total":len(plan["jobs"]),"results":results,"updated_at":time.time(),"elapsed_seconds":time.time()-started,**extra})
    for job in plan["jobs"]:
        jid=job["id"]; dest=out/jid
        if any(results.get(d,{}).get("stage")!="verified" for d in job["depends"]):
            results[jid]={"stage":"blocked","reason":"dependency failed"}; continue
        if dest.exists():
            if not (dest/"manifest.json").exists():
                results[jid]={"stage":"incomplete","reason":"Existing partial output retained; use a new run path"}; continue
            manifest=json.loads((dest/"manifest.json").read_text())
            if manifest.get("status")!="completed":
                results[jid]={"stage":"incomplete","reason":"Existing incomplete manifest retained"}; continue
        else:
            command=[sys.executable,str(source/"experiments/study"/job["runner"]),*job["args"],"--out",str(dest)]
            write_json(out/f"{jid}.command.json",command)
            with (out/f"{jid}.log").open("w") as log:
                current=subprocess.Popen(command,cwd=source,env=env,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
                print(f"START {jid} pid={current.pid}",flush=True)
                while current.poll() is None:
                    status(jid,"running",child_pid=current.pid)
                    time.sleep(10)
                code=current.returncode; current=None
            write_json(out/f"{jid}.exit.json",{"exit_code":code,"finished_at":time.time()})
            if code:
                results[jid]={"stage":"failed","exit_code":code}; print(f"FAILED {jid}: {code}",flush=True); continue
        with (out/f"{jid}.verify.log").open("w") as log:
            current=subprocess.Popen([sys.executable,str(source/"experiments/study"/job["verify"]),str(dest)],
                                     cwd=source,env=env,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
            while current.poll() is None:
                status(jid,"verifying",child_pid=current.pid); time.sleep(5)
            code=current.returncode; current=None
        results[jid]={"stage":"verified" if code==0 else "verification_failed","exit_code":code}
        print(f"{results[jid]['stage'].upper()} {jid}",flush=True)
        status(jid,"between_jobs")
        with (out/"report.log").open("a") as log:
            report=subprocess.run([sys.executable,str(source/"experiments/study/summarize_stage2.py"),"--batch",str(out)],
                                  cwd=source,env=env,stdout=log,stderr=subprocess.STDOUT)
        if report.returncode: print(f"REPORT_FAILED exit={report.returncode}; see report.log",flush=True)
    failed=any(v["stage"]!="verified" for v in results.values())
    status(None,"completed_with_failures" if failed else "completed")
    write_json(out/"queue.exit.json",{"exit_code":int(failed),"finished_at":time.time()})
    raise SystemExit(int(failed))


if __name__=="__main__": main()
