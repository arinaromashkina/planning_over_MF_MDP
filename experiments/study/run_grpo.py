"""Offline LIST pilot: SFT, SFT-extra, REINFORCE, GRPO-Recall and GRPO-nDCG."""
from __future__ import annotations
import argparse
import copy
from pathlib import Path
import time
import numpy as np
import pandas as pd
import torch
from torch import nn
from mf_mdp.study.data import load_events, split_events, history_for_root, Root, training_role
from mf_mdp.study.ials import Confidence, FactorSpace
from mf_mdp.study.metrics import stable_rank, ranking_metrics
from mf_mdp.study.policy import ListPolicy, rollout, masked_log_probs, exact_kl, group_advantages, clipped_surrogate
from common import write_json, code_hashes, environment, complete_manifest, sha


def training_roots(split):
    e=split.events; roots=[]
    for user,rows in split.user_rows.items():
        if training_role(e.dataset,user)!="policy":continue
        positive=rows[(split.roles[rows]==1)&e.positive[rows]]
        for w in range(min(3,len(positive)//5)):
            target_rows=positive[len(positive)-5*(w+1):len(positive)-5*w if w else None]
            cutoff=e.time[target_rows[0]]
            prefix=rows[(split.roles[rows]>=0)&(split.roles[rows]<=1)&(e.time[rows]<cutoff)]
            targets=set(e.item[target_rows].tolist())-set(e.item[prefix].tolist())
            if targets and len(set(e.item[prefix[e.positive[prefix]]].tolist()))>=5:
                roots.append(Root(user,f"{user}:L:{w}",prefix,target_rows,targets,"L"))
    return roots


def materialize(roots,e,space,item_map,popularity):
    X=[];vectors=[];masks=[];hits=[];pools=[]
    for root in roots:
        hist,_=history_for_root(e,root.prefix,item_map);state=space.from_history(hist,Confidence("C3"))
        excluded=set(e.item[root.prefix].tolist())
        catalog=np.arange(len(space.V))
        if e.dataset in ("YAMBDA","VK_IP","VK_UP"):
            catalog=np.array(stable_rank(catalog,popularity.astype(float),5000))
        available=np.array([i for i in catalog if int(space.item_keys[i]) not in excluded],int)
        values=space.score_many(state,available,Confidence("C3"))
        pool=np.array(stable_rank(available,values["cos"],100),int);pools.append(pool)
        values=space.score_many(state,pool,Confidence("C3"));d=space.V.shape[1]
        features=np.zeros((100,3*d+4));vs=np.zeros((100,d));mask=np.zeros(100,bool);hit=np.zeros(100,bool)
        n=len(pool);v=space.V[pool];u=np.repeat(state.u[None,:],n,axis=0)
        features[:n]=np.concatenate([u,v,u*v,values["dot"][:,None],values["cos"][:,None],
                                      np.full((n,1),float(np.linalg.norm(state.u)==0)),values["leverage"][:,None]],axis=1)
        vs[:n]=v;mask[:n]=True;hit[:n]=[int(space.item_keys[i]) in root.targets for i in pool]
        X.append(features);vectors.append(vs);masks.append(mask);hits.append(hit)
    return np.array(X),np.array(vectors),np.array(masks),np.array(hits),pools


def main():
    parser=argparse.ArgumentParser()
    for name in ["data","dataset","protocol","factors","out"]:parser.add_argument("--"+name,required=True)
    parser.add_argument("--seed",type=int,default=17);parser.add_argument("--collections",type=int,default=20)
    parser.add_argument("--max-train-roots",type=int,default=512);parser.add_argument("--max-valid-roots",type=int,default=128)
    args=parser.parse_args();out=Path(args.out);out.mkdir(parents=True,exist_ok=False)
    started=time.monotonic();torch.manual_seed(args.seed);torch.set_num_threads(1)
    device="cuda" if torch.cuda.is_available() else "cpu";rng=np.random.default_rng(2026)
    write_json(out/"status.json",{"stage":"preparing_roots","device":device})
    e=load_events(args.data,args.dataset);split=split_events(e,args.protocol)
    factors=np.load(args.factors);space=FactorSpace(factors["V"],.1,factors["items"])
    item_map={int(i):j for j,i in enumerate(space.item_keys)}
    tr=training_roots(split);va=split.roots("V")
    tr=[tr[i] for i in sorted(rng.choice(len(tr),min(len(tr),args.max_train_roots),False))]
    va=[va[i] for i in sorted(rng.choice(len(va),min(len(va),args.max_valid_roots),False))]
    if not tr or not va:raise ValueError("No eligible policy training/validation roots")
    fit=e.item[(split.roles==0)&e.positive]
    popularity=np.bincount([item_map[int(i)] for i in fit],minlength=len(space.V))
    x,v,mask,hits,pools=materialize(tr+va,e,space,item_map,popularity)
    mean=x[:len(tr)][mask[:len(tr)]].mean(0);std=np.maximum(x[:len(tr)][mask[:len(tr)]].std(0),1e-5)
    X=torch.tensor((x-mean)/std,dtype=torch.float32,device=device);V=torch.tensor(v,dtype=torch.float32,device=device)
    Mask=torch.tensor(mask,device=device);Hits=torch.tensor(hits,device=device)
    N=torch.tensor([len(r.targets) for r in tr+va],dtype=torch.float32,device=device)
    train=np.arange(len(tr));valid=np.arange(len(tr),len(tr)+len(va));d=space.V.shape[1]
    initial=ListPolicy(x.shape[-1],d).to(device)
    def supervised(model,steps,seed,name):
        generator=np.random.default_rng(seed);opt=torch.optim.AdamW(model.parameters(),lr=1e-3)
        for step in range(steps):
            if step % 20 == 0: write_json(out/"status.json",{"stage":"supervised_training","model":name,"step":step,"total":steps})
            ids=generator.choice(train,min(32,len(train)),replace=False)
            available=Mask[ids].clone();prefix=torch.zeros((len(ids),d),device=device);losses=[]
            for t in range(10):
                support=available.clone();empty=~support.any(-1);support[empty,0]=True
                lp=masked_log_probs(model(X[ids],prefix/max(t,1),t),support)
                target=Hits[ids]&available;usable=target.any(-1)
                if usable.any():losses.append(-torch.logsumexp(lp[usable].masked_fill(~target[usable],-torch.inf),-1).mean())
                action=torch.where(usable,target.int().argmax(-1),lp.argmax(-1))
                prefix+=V[ids,action]*~empty[:,None];available.scatter_(1,action[:,None],False)
            if losses:
                opt.zero_grad();loss=torch.stack(losses).mean();loss.backward();nn.utils.clip_grad_norm_(model.parameters(),1.);opt.step()
        return model.eval()
    initial=supervised(initial,80,args.seed,"SFT");reference=copy.deepcopy(initial).eval()
    for p in reference.parameters():p.requires_grad_(False)
    models={"SFT":copy.deepcopy(initial),"SFT-extra":supervised(copy.deepcopy(initial),2*args.collections,args.seed+1,"SFT-extra")}
    learning=[];example=None
    for name in ["GRPO-R6","GRPO-R7","REINFORCE-R6"]:
        model=copy.deepcopy(initial).eval();opt=torch.optim.AdamW(model.parameters(),lr=1e-4)
        generator=np.random.default_rng(args.seed+2);torch.manual_seed(args.seed+2)
        for collection in range(args.collections):
            ids_np=generator.choice(train,min(32,len(train)),replace=False);ids=torch.tensor(ids_np,device=device).repeat_interleave(8)
            old=copy.deepcopy(model).eval()
            trajectory=rollout(old,X[ids],V[ids],Mask[ids],10,True)
            hit=Hits[ids].gather(1,trajectory["actions"]).float()*trajectory["active"]
            if name=="GRPO-R7":
                discount=1/torch.log2(torch.arange(2,12,device=device,dtype=torch.float32))
                ideal=(discount[None,:]*(torch.arange(10,device=device)[None,:]<N[ids,None])).sum(1)
                rewards=(hit*discount).sum(1)/ideal
            else:rewards=hit.sum(1)/N[ids]
            grouped=rewards.reshape(len(ids_np),8)
            adv=group_advantages(grouped) if name.startswith("GRPO") else (grouped-(grouped.sum(-1,keepdim=True)-grouped)/7).detach()
            advantage=adv.reshape(-1);epochs=2 if name.startswith("GRPO") else 1
            for epoch in range(epochs):
                terms=[];kls=[];ratios=[]
                for t in range(10):
                    support=trajectory["masks"][:,t];prefix=trajectory["prefix_means"][:,t]
                    lp=masked_log_probs(model(X[ids],prefix,t),support)
                    with torch.no_grad():rlp=masked_log_probs(reference(X[ids],prefix,t),support)
                    chosen=lp.gather(1,trajectory["actions"][:,t,None]).squeeze(1)
                    kl=exact_kl(lp,rlp,support)
                    objective=clipped_surrogate(chosen,trajectory["old_logp"][:,t],advantage) if name.startswith("GRPO") else chosen*advantage
                    terms.append((objective-.02*kl)*trajectory["active"][:,t]);kls.append(kl.detach())
                    ratios.append((chosen.detach()-trajectory["old_logp"][:,t]).exp())
                loss=-(torch.stack(terms,1).sum(1)/trajectory["active"].sum(1).clamp(min=1)).mean()
                opt.zero_grad();loss.backward();nn.utils.clip_grad_norm_(model.parameters(),1.);opt.step()
            learning.append({"model":name,"collection":collection,"reward":float(rewards.mean()),
                             "zero_variance_fraction":float((grouped.std(-1,correction=0)==0).float().mean()),
                             "KL":float(torch.stack(kls).mean()),"clip_fraction":float((abs(torch.stack(ratios)-1)>.2).float().mean()),
                             "generated_actions":int(trajectory["active"].sum()),"optimizer_steps":epochs})
            if example is None:
                example={"rewards":grouped[:1].cpu().tolist(),"advantages":adv[:1].cpu().tolist(),
                         "actions":trajectory["actions"][:8].cpu().tolist(),"old_logp":trajectory["old_logp"][:8].cpu().tolist(),
                         "masks":trajectory["masks"][:8].cpu().tolist(),"prefix_means":trajectory["prefix_means"][:8].cpu().tolist()}
            write_json(out/"status.json",{"stage":"training_policy","model":name,"collection":collection+1,"total":args.collections})
            if (collection+1)%25==0 or collection+1==args.collections:
                pd.DataFrame(learning).to_csv(out/"learning_curves.csv",index=False)
                checkpoint_dir=out/"checkpoints";checkpoint_dir.mkdir(exist_ok=True)
                torch.save({"state_dict":model.state_dict(),"optimizer":opt.state_dict(),
                            "collection":collection+1,"mean":mean,"std":std,"factor_id":space.id,
                            "numpy_rng":generator.bit_generator.state,"torch_rng":torch.get_rng_state()},
                           checkpoint_dir/f"{name}_{collection+1:04d}.pt")
                print(f"{name}: {collection+1}/{args.collections}",flush=True)
        models[name]=model.eval()
    rankings=[];metrics=[];timings=[]
    for name,model in models.items():
        torch.save({"state_dict":model.state_dict(),"mean":mean,"std":std,"factor_id":space.id,
                    "feature_dim":x.shape[-1],"item_dim":d},out/f"{name}.pt")
        for start in range(0,len(valid),16):
            ids=valid[start:start+16];trajectory=rollout(model,X[ids],V[ids],Mask[ids],10,False)
            for j,index in enumerate(ids):
                root=va[index-len(tr)];actions=trajectory["actions"][j][trajectory["active"][j]].cpu().tolist()
                recs=[int(space.item_keys[pools[index][a]]) for a in actions]
                pool=set(space.item_keys[pools[index]].tolist());result=ranking_metrics(recs,root.targets,pool=pool)
                metrics.append(dict(root_id=root.root_id,user_key=root.user,seed=args.seed,method_id=name,**result))
                rankings.extend(dict(root_id=root.root_id,user_key=root.user,seed=args.seed,method_id=name,rank=r+1,item_key=i) for r,i in enumerate(recs))
        for index in valid[:32]:
            if device=="cuda":torch.cuda.synchronize()
            tic=time.perf_counter_ns();rollout(model,X[index:index+1],V[index:index+1],Mask[index:index+1],10,False)
            if device=="cuda":torch.cuda.synchronize()
            timings.append({"method":name,"root_id":va[index-len(tr)].root_id,"duration_ns":time.perf_counter_ns()-tic,"scope":"policy_only_precomputed_features"})
    # Exact same users, factors and candidate pools as every learned policy.
    for name,column in [("Static-dot",3*d),("Static-cos",3*d+1)]:
        for index in valid:
            root=va[index-len(tr)];pool=pools[index]
            chosen=stable_rank(np.arange(len(pool)),x[index,:len(pool),column],10)
            recs=[int(space.item_keys[pool[a]]) for a in chosen]
            result=ranking_metrics(recs,root.targets,pool=set(space.item_keys[pool].tolist()))
            metrics.append(dict(root_id=root.root_id,user_key=root.user,seed=args.seed,method_id=name,**result))
            rankings.extend(dict(root_id=root.root_id,user_key=root.user,seed=args.seed,method_id=name,rank=r+1,item_key=i) for r,i in enumerate(recs))
    pd.DataFrame(rankings).to_parquet(out/"rankings.parquet",index=False);pd.DataFrame(metrics).to_parquet(out/"metrics.parquet",index=False)
    pd.DataFrame([{"root_id":r.root_id,"item_key":i} for r in va for i in sorted(r.targets)]).to_parquet(out/"targets.parquet",index=False)
    pd.DataFrame([{"root_id":r.root_id,"item_key":int(space.item_keys[i]),"rank":rank+1} for r,pool in zip(va,pools[len(tr):]) for rank,i in enumerate(pool)]).to_parquet(out/"candidates.parquet",index=False)
    pd.DataFrame(learning).to_csv(out/"learning_curves.csv",index=False);pd.DataFrame(timings).to_csv(out/"timings.csv",index=False)
    pd.DataFrame(metrics).groupby("method_id")[["recall","ndcg","reachable_recall"]].mean().to_csv(out/"summary.csv")
    write_json(out/"rollout_example.json",example)
    write_json(out/"checks.json",{"test_evaluated":False,"training_roots":len(tr),"validation_roots":len(va),
         "train_unreachable_fraction":float((~hits[:len(tr)].any(1)).mean()),"same_initial_weights":True})
    write_json(out/"status.json",{"stage":"completed"})
    complete_manifest(out,{"owner":"A13","evidence":"LIST","stage":"validation","config":vars(args),
        "code":code_hashes(),"environment":environment(),"device":device,"split_id":split.id,
        "factor_file_sha256":sha(args.factors),"wall_seconds":time.monotonic()-started,
        "limitations":["Fixed-budget pilot; no confirmatory conclusion","Each run uses one seed and capped roots; aggregate replications separately",
                       "Latency excludes root construction and retrieval; H12 is not tested",
                       "SFT-extra matched optimizer steps, not elapsed time"]})
if __name__=="__main__":main()
