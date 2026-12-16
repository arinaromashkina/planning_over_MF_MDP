"""Validation LIST experiment: confidence trees and particle outcome models."""
from __future__ import annotations
import argparse
from pathlib import Path
import time
import numpy as np
import pandas as pd
import torch
from mf_mdp.study.data import load_events, split_events, history_for_root
from mf_mdp.study.ials import FactorSpace, Confidence
from mf_mdp.study.metrics import ranking_metrics, stable_rank
from mf_mdp.study.planning import OutcomeState, outcome_step, optimistic_mcts
from mf_mdp.study.world import Response
from common import write_json, code_hashes, environment, complete_manifest, sha


def main():
    parser=argparse.ArgumentParser()
    for name in ["data","dataset","protocol","factors","out"]:parser.add_argument("--"+name,required=True)
    parser.add_argument("--response");parser.add_argument("--max-roots",type=int,default=64)
    parser.add_argument("--seed",type=int,default=17)
    args=parser.parse_args();out=Path(args.out);out.mkdir(parents=True,exist_ok=False)
    started=time.monotonic();torch.set_num_threads(1);device="cuda" if torch.cuda.is_available() else "cpu"
    e=load_events(args.data,args.dataset);split=split_events(e,args.protocol)
    factors=np.load(args.factors);space=FactorSpace(factors["V"],.1,factors["items"])
    mapping={int(i):j for j,i in enumerate(space.item_keys)}
    roots=split.roots("V");rng=np.random.default_rng(2026)
    roots=[roots[i] for i in sorted(rng.choice(len(roots),min(len(roots),args.max_roots),False))]
    strength=e.strength[(split.roles==0)&e.positive];mu=float(np.nanmean(strength))
    model=None
    if args.response:
        checkpoint=torch.load(args.response,map_location=device,weights_only=False)
        assert checkpoint["factor_id"]==space.id,"Response factors differ from planner factors"
        model=Response(checkpoint["feature_dim"]).to(device);model.load_state_dict(checkpoint["state_dict"]);model.eval()
        mean,std=checkpoint["mean"],checkpoint["std"]
        slope=checkpoint.get("calibration_slope",1/checkpoint.get("temperature",1.))
        intercept=checkpoint.get("calibration_intercept",0.)
    @torch.no_grad()
    def probabilities(states,candidates):
        rows=[]
        for state in states:
            vals=space.score_many(state.mf,candidates,Confidence());v=space.V[candidates]
            u=np.repeat(state.mf.u[None,:],len(v),axis=0)
            raw=np.concatenate([u,v,u*v,vals["dot"][:,None],vals["cos"][:,None],
                                np.full((len(v),1),float(np.linalg.norm(state.mf.u)==0)),vals["leverage"][:,None]],axis=1)
            rows.append(raw)
        raw=np.array(rows);n=raw.shape[-1]
        x=torch.tensor(((raw-mean[:n])/std[:n]).reshape(-1,n),device=device,dtype=torch.float32)
        return torch.sigmoid(model(x)*slope+intercept).cpu().numpy().reshape(len(states),len(candidates))
    rankings=[];metrics=[];timings=[];candidates_rows=[];target_rows=[];checks=[];counters=[]
    for j,root in enumerate(roots):
        hist,x=history_for_root(e,root.prefix,mapping);ref=space.from_history(hist,Confidence())
        excluded=set(e.item[root.prefix].tolist());available=np.array([i for i in range(len(space.V)) if int(space.item_keys[i]) not in excluded],int)
        vals=space.score_many(ref,available,Confidence());pool=np.array(stable_rank(available,vals["cos"],100),int)
        candidates_rows.extend(dict(root_id=root.root_id,item_key=int(space.item_keys[i]),rank=r+1) for r,i in enumerate(pool))
        target_rows.extend(dict(root_id=root.root_id,item_key=i) for i in sorted(root.targets))
        outputs={}
        for scheme in ["C0","C1","C2","C3","C3-bin","C4"]:
            cfg=Confidence(scheme,strength_mean=mu);state=space.from_history(hist,cfg,x)
            values=space.score_many(state,pool,cfg)
            outputs[scheme+".static_cos"]=stable_rank(pool,values["cos"],10)
            outputs[scheme+".plan1_cos"]=stable_rank(pool,values["cos"]+.1/(1+abs(values["self_shift"])),10)
            tic=time.perf_counter_ns();recs,count=optimistic_mcts(space,state,pool,cfg)
            timings.append(dict(root_id=root.root_id,method=scheme+".PlanK-study",duration_ns=time.perf_counter_ns()-tic,scope="tree_given_state_and_pool"))
            outputs[scheme+".PlanK-study"]=recs;counters.append(dict(root_id=root.root_id,scheme=scheme,**{k:v for k,v in count.items() if k!="root_visits"}))
        if model is not None and len(pool):
            for mode in ["optimistic","binary","no_update"]:
                states=[OutcomeState(ref) for _ in range(16)];recs=[];generator=np.random.default_rng(args.seed+j)
                for t in range(min(10,len(pool))):
                    available=np.array([i for i in pool if i not in recs],int)
                    p=probabilities(states,available)
                    action=stable_rank(available,p.mean(0),1)[0];col=int(np.flatnonzero(available==action)[0]);recs.append(action)
                    uniforms=generator.random(16)
                    if mode!="no_update":
                        states=[outcome_step(space,s,action,"accept" if mode=="optimistic" or uniforms[k]<p[k,col] else "pass") for k,s in enumerate(states)]
                outputs[mode]=recs
            checks.append(outputs["optimistic"][0]==outputs["binary"][0]==outputs["no_update"][0])
        for name,recs in outputs.items():
            keys=[int(space.item_keys[i]) for i in recs]
            result=ranking_metrics(keys,root.targets,pool=set(space.item_keys[pool].tolist()))
            metrics.append(dict(root_id=root.root_id,user_key=root.user,seed=args.seed,method_id=name,**result))
            rankings.extend(dict(root_id=root.root_id,user_key=root.user,seed=args.seed,method_id=name,rank=r+1,item_key=i) for r,i in enumerate(keys))
        write_json(out/"status.json",{"stage":"ranking","completed":j+1,"total":len(roots)})
    for name,rows in [("rankings",rankings),("metrics",metrics),("candidates",candidates_rows),("targets",target_rows)]:
        pd.DataFrame(rows).to_parquet(out/f"{name}.parquet",index=False)
    pd.DataFrame(metrics).groupby("method_id")[["recall","ndcg"]].mean().to_csv(out/"summary.csv")
    pd.DataFrame(timings).to_csv(out/"timings.csv",index=False);pd.DataFrame(counters).to_csv(out/"search_counters.csv",index=False)
    assert all(checks)
    write_json(out/"checks.json",{"first_action_invariant":all(checks),"tested_roots":len(checks),"test_evaluated":False})
    write_json(out/"status.json",{"stage":"completed"})
    complete_manifest(out,{"owner":"A05/A07/A12","evidence":"LIST","stage":"validation","config":vars(args),
        "code":code_hashes(),"environment":environment(),"factor_file_sha256":sha(args.factors),
        "response_file_sha256":sha(args.response) if args.response else None,
        "wall_seconds":time.monotonic()-started,"limitations":["Validation pilot, one seed and capped roots",
            "Tree latency excludes initial state and retrieval; H12 is not tested","PlanK-study is root_topK, not legacy paper trajectory readout"]})
if __name__=="__main__":main()
