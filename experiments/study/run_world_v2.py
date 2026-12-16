"""Expanded validation with separate fit, stopping, and calibration partitions."""
from __future__ import annotations
import argparse
from pathlib import Path
import time
import json
import numpy as np
import pandas as pd
import torch
from torch import nn
from mf_mdp.study.data import load_events, split_events, history_for_root, training_role
from mf_mdp.study.ials import FactorSpace, Confidence, Pair
from mf_mdp.study.world import features, Response, Hybrid, NeuralWorld, binary_metrics
from common import write_json, code_hashes, environment, complete_manifest, sha


from mf_mdp.study.calibration import chronological_parts, fit_affine_calibrator

def prepare(split, space, item_map, role, max_users, max_events, popularity, progress):
    e = split.events; records = []; windows = []
    eligible = [u for u in split.user_rows if training_role(e.dataset, u) == role]
    rng = np.random.default_rng(2026)
    selected = sorted(rng.choice(eligible, min(max_users, len(eligible)), replace=False).tolist())
    for number, user in enumerate(selected):
        rows = split.user_rows[user]; frows = rows[split.roles[rows] == 0]
        hist, _ = history_for_root(e, frows, item_map)
        state = space.from_history(hist, Confidence("C3"))
        context = [(item_map[int(e.item[r])], float(e.positive[r])) for r in frows if int(e.item[r]) in item_map][-20:]
        past_events = len(frows)
        for window_role in [1, 2]:
            stream = rows[split.roles[rows] == window_role]
            known = np.array([int(r) for r in stream if int(e.item[r]) in item_map], dtype=int)
            if not len(known):
                continue
            # Recent L samples reduce temporal mismatch; V begins at its true boundary.
            cutoff = e.time[known[max(0, len(known)-max_events)]] if window_role == 1 else e.time[known[min(len(known),max_events)-1]]
            sequence = []
            breaks = np.flatnonzero(np.diff(e.time[stream])) + 1
            for group in np.split(stream, breaks):
                timestamp = e.time[group[0]]
                if window_role == 2 and timestamp > cutoff:
                    break
                capture = timestamp >= cutoff if window_role == 1 else timestamp <= cutoff
                if len(group) != 1:
                    sequence = []
                for r in group:
                    r = int(r); key = int(e.item[r])
                    if key not in item_map:
                        sequence = []
                        continue
                    item = item_map[key]
                    if not capture:
                        continue
                    ids = np.full(20, -1, np.int32); outcomes = np.zeros(20, np.float32)
                    for j, (i, o) in enumerate(context):
                        ids[j], outcomes[j] = i, o
                    old_pair = state.pairs.get(item, Pair(1, 0))
                    raw = np.r_[features(space, state, item), np.log1p(popularity[item]),
                                np.log1p(past_events), np.linalg.norm(state.u), np.linalg.norm(space.V[item])]
                    idx = len(records)
                    records.append({"x":raw,"y":float(e.positive[r]),"item":item,
                                    "context_ids":ids,"context_y":outcomes,"length":len(context),
                                    "user":user,"event":r,"time":timestamp,"role":window_role,
                                    "fresh":old_pair == Pair(1,0)})
                    if len(group) == 1:
                        if not sequence:
                            root_u, root_P = state.u.copy(), state.P.copy()
                        sequence.append(idx)
                        if len(sequence) == 3:
                            rr = [records[i] for i in sequence]
                            if all(x["fresh"] for x in rr) and len({x["item"] for x in rr}) == 3:
                                windows.append({"indices":sequence,"u":root_u,"P":root_P,"user":user,"role":window_role})
                            sequence = []
                # Update only after all predictions in a complete timestamp group.
                for r in group:
                    key = int(e.item[r]); past_events += 1
                    if key not in item_map:
                        continue
                    item = item_map[key]
                    if e.positive[r]:
                        old_pair = state.pairs.get(item, Pair(1,0))
                        state = space.commit(state, space.preview(state,item,Confidence("C3").positive(old_pair)))
                    context = (context+[(item,float(e.positive[r]))])[-20:]
            if number % 16 == 0:
                progress({"stage":"preparing_features","group":role,"users_done":number+1,
                          "users_total":len(selected),"records":len(records),"windows":len(windows)})
    return records, windows


class Logistic(nn.Module):
    def __init__(self, feature_dim):
        super().__init__(); self.linear = nn.Linear(feature_dim,1)
    def forward(self, x):
        return self.linear(x).squeeze(-1)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data",required=True); parser.add_argument("--dataset",default="KuaiRec")
    parser.add_argument("--protocol",choices=["LLN","GTS"],required=True)
    parser.add_argument("--factors",required=True); parser.add_argument("--out",required=True)
    parser.add_argument("--max-users",type=int,default=256); parser.add_argument("--max-events",type=int,default=512)
    parser.add_argument("--epochs",type=int,default=20); parser.add_argument("--seed",type=int,default=17)
    args=parser.parse_args(); out=Path(args.out); out.mkdir(parents=True,exist_ok=False)
    torch.manual_seed(args.seed); torch.set_num_threads(1); rng=np.random.default_rng(args.seed)
    started=time.monotonic(); device="cuda" if torch.cuda.is_available() else "cpu"
    def progress(value):
        write_json(out/"status.json",{**value,"elapsed_seconds":time.monotonic()-started,"device":device})
        print(json.dumps(value),flush=True)
    progress({"stage":"loading_data"})
    e=load_events(args.data,args.dataset)
    if not e.exposure_known: raise ValueError("Response study requires observed exposure outcomes")
    split=split_events(e,args.protocol); factor=np.load(args.factors); V,keys=factor["V"],factor["items"]
    space=FactorSpace(V,.1,keys); item_map={int(i):j for j,i in enumerate(keys)}
    fit_items=e.item[(split.roles==0)&e.positive]
    popularity=np.bincount([item_map[int(i)] for i in fit_items],minlength=len(keys))
    records,windows=prepare(split,space,item_map,"world",args.max_users,args.max_events,popularity,progress)
    judge_records,_=prepare(split,space,item_map,"judge",max(16,args.max_users//2),args.max_events,popularity,progress)
    judge_start=len(records); records.extend(judge_records)
    x=np.stack([r["x"] for r in records]); y=np.array([r["y"] for r in records],np.float32)
    ids=np.stack([r["context_ids"] for r in records]); context_y=np.stack([r["context_y"] for r in records])
    # Keep compact IDs; materialize histories per batch, not as one large GPU array.
    lengths=np.array([r["length"] for r in records]); fresh=np.array([r["fresh"] for r in records])
    roles=np.array([r["role"] for r in records]); users=np.array([r["user"] for r in records])
    times=np.array([r["time"] for r in records]); parts=chronological_parts(users,times,roles)
    world=np.arange(len(records))<judge_start
    train=np.flatnonzero(world&(parts==0)); stop=np.flatnonzero(world&(parts==1))
    cal=np.flatnonzero(world&(parts==2)); valid=np.flatnonzero(world&(parts==3))
    jt=np.flatnonzero(~world&(parts==0)); js=np.flatnonzero(~world&(parts==1)); jc=np.flatnonzero(~world&(parts==2))
    if min(map(len,[train,stop,cal,valid,jt,js,jc]))==0: raise ValueError("Missing fit/stopping/calibration/validation partition")
    Y=torch.tensor(y,device=device); Len=torch.tensor(lengths,device=device)
    ids_t=torch.tensor(ids,device=device); ctx_y=torch.tensor(context_y,device=device)
    V_t=torch.tensor(V,dtype=torch.float32,device=device)
    shuffled=ids.copy(); shuffled_y=context_y.copy(); shuffler=np.random.default_rng(2026)
    for i,n in enumerate(lengths):
        perm=shuffler.permutation(n); shuffled[i,:n]=ids[i,perm]; shuffled_y[i,:n]=context_y[i,perm]
    sid=torch.tensor(shuffled,device=device); sy=torch.tensor(shuffled_y,device=device)
    d=V.shape[1]; n0,n1,n2=3*d+3,3*d+4,3*d+5
    normalizers={}; predictions=[]; learning=[]; models={}; calibrators={}; stats={}
    core=list(range(n1)); extra=list(range(n2,x.shape[1])); judge_cols=list(range(n0))+extra
    definitions=[("X0",Response(n0),list(range(n0)),train,stop,cal,valid),
                 ("X1",Response(n1),core,train,stop,cal,valid),
                 ("X1-fresh",Response(n1),core,train[fresh[train]],stop[fresh[stop]],cal[fresh[cal]],valid[fresh[valid]]),
                 ("X2-fresh",Response(n2),list(range(n2)),train[fresh[train]],stop[fresh[stop]],cal[fresh[cal]],valid[fresh[valid]]),
                 ("A-wide",Response(n1,width=256),core,train,stop,cal,valid),
                 ("B-GRU",Hybrid(n1,d,"gru"),core,train,stop,cal,valid),
                 ("Set20",Hybrid(n1,d,"set",set_width=round((3*64*(d+1+64)+6*64-64)/(d+66))),core,train,stop,cal,valid),
                 ("B-shuffle",Hybrid(n1,d,"gru"),core,train,stop,cal,valid),
                 ("Qdot",Logistic(2),[3*d,3*d+1],train,stop,cal,valid),
                 ("J0",Logistic(len(judge_cols)),judge_cols,jt,js,jc,valid),
                 ("J1",Response(len(judge_cols),width=32),judge_cols,jt,js,jc,valid)]
    def forward(model,idx,name,X):
        if not isinstance(model,Hybrid): return model(X[idx])
        ix,yy=(sid,sy) if name=="B-shuffle" else (ids_t,ctx_y)
        chosen=ix[idx]; context=torch.cat([V_t[chosen.clamp(min=0)],yy[idx,:,None]],-1)
        context[chosen<0]=0
        return model(X[idx],context,Len[idx])
    def logits_for(model,indices,name,X):
        with torch.no_grad():
            return np.concatenate([forward(model,indices[start:start+1024],name,X).cpu().numpy()
                                   for start in range(0,len(indices),1024)])
    calibration_rows=[]
    for name,model,columns,tr,st,ca,va in definitions:
        if min(map(len,[tr,st,ca,va]))==0 or len(np.unique(y[ca]))<2:
            raise ValueError(f"Insufficient partitions/classes for {name}")
        # Paired model comparisons share initialization seeds and minibatch order.
        torch.manual_seed(args.seed)
        for layer in model.modules():
            if hasattr(layer,"reset_parameters"): layer.reset_parameters()
        rng=np.random.default_rng(args.seed)
        mean=x[tr][:,columns].mean(0); std=np.maximum(x[tr][:,columns].std(0),1e-5)
        normalizers[name]=(mean,std)
        X=torch.tensor((x[:,columns]-mean)/std,dtype=torch.float32,device=device)
        model=model.to(device); optimizer=torch.optim.AdamW(model.parameters(),lr=1e-3)
        best,stale,saved=float("inf"),0,None
        for epoch in range(args.epochs):
            model.train(); permutation=rng.permutation(tr); total_loss=0.; total_n=0
            for start in range(0,len(permutation),1024):
                idx=permutation[start:start+1024]; optimizer.zero_grad()
                loss=nn.functional.binary_cross_entropy_with_logits(forward(model,idx,name,X),Y[idx])
                loss.backward(); nn.utils.clip_grad_norm_(model.parameters(),1.); optimizer.step()
                total_loss+=float(loss.detach())*len(idx); total_n+=len(idx)
            model.eval(); stop_logits=logits_for(model,st,name,X)
            loss_stop=float(np.mean(np.logaddexp(0.,stop_logits)-y[st]*stop_logits))
            learning.append({"model":name,"epoch":epoch,"train_logloss":total_loss/total_n,"stop_logloss":loss_stop})
            pd.DataFrame(learning).to_csv(out/"learning_curves.csv",index=False)
            progress({"stage":"training","model":name,"epoch":epoch+1,"total_epochs":args.epochs,"stop_logloss":loss_stop})
            if loss_stop<best:
                best,stale=loss_stop,0; saved={k:v.detach().cpu().clone() for k,v in model.state_dict().items()}
            else: stale+=1
            if stale>=3: break
        model.load_state_dict(saved); model.eval()
        cz=logits_for(model,ca,name,X); a,b=fit_affine_calibrator(cz,y[ca]); calibrators[name]=(a,b)
        vz=logits_for(model,va,name,X); raw=np.exp(-np.logaddexp(0.,-vz)); prob=np.exp(-np.logaddexp(0.,-(a*vz+b)))
        stats[name]={**binary_metrics(prob,y[va]),"raw":binary_metrics(raw,y[va]),"slope":a,"intercept":b,
                     "parameters":sum(p.numel() for p in model.parameters()),"train_rows":len(tr),"stop_rows":len(st),"calibration_rows":len(ca)}
        models[name]=model
        torch.save({"state_dict":saved,"mean":mean,"std":std,"calibration_slope":a,"calibration_intercept":b,
                    "columns":columns,"feature_dim":len(columns),"factor_id":space.id,"model_id":name},out/f"{name}.pt")
        predictions.extend({"model":name,"user":int(users[i]),"event":records[i]["event"],"prob":float(p),"raw_prob":float(q),"y":float(y[i])} for i,p,q in zip(va,prob,raw))
        calibration_rows.extend({"model":name,"user":int(users[i]),"event":records[i]["event"],"logit":float(z),"y":float(y[i])} for i,z in zip(ca,cz))
    mean,std=normalizers["X1"]
    q0=np.full(len(valid),float(y[train].mean())); stats["Q0"]=binary_metrics(q0,y[valid])
    predictions.extend({"model":"Q0","user":int(users[i]),"event":records[i]["event"],"prob":float(p),"raw_prob":float(p),"y":float(y[i])} for i,p in zip(valid,q0))
    # Learned dynamics receives the same initial u,P and then only simulated/observed outcomes.
    wi = np.array([w["indices"] for w in windows], dtype=int)
    if len(wi):
        wr = np.array([np.concatenate([w["u"], w["P"][np.tril_indices(d)]]) for w in windows])
        wt = np.flatnonzero(np.all(np.isin(wi, train), axis=1)); wc = np.flatnonzero(np.all(np.isin(wi, stop), axis=1)); wv = np.flatnonzero(np.all(np.isin(wi, valid), axis=1))
        if min(len(wt),len(wc),len(wv)):
            rm, rs = wr[wt].mean(0), np.maximum(wr[wt].std(0), 1e-5)
            R = torch.tensor((wr-rm)/rs,dtype=torch.float32,device=device)
            I = torch.tensor(V[np.array([[records[i]["item"] for i in inds] for inds in wi])],dtype=torch.float32,device=device)
            WY = Y[wi]
            for name, static in [("C-neural",False),("C-static",True)]:
                model=NeuralWorld(d,static=static).to(device); optim=torch.optim.AdamW(model.parameters(),lr=1e-3)
                best=float("inf"); stale=0; saved=None
                for epoch in range(args.epochs):
                    progress({"stage":"training_dynamics","model":name,"epoch":epoch+1,"total_epochs":args.epochs})
                    model.train()
                    perm=rng.permutation(wt)
                    for start in range(0,len(perm),256):
                        ids_b=perm[start:start+256];optim.zero_grad()
                        loss=nn.functional.binary_cross_entropy_with_logits(model(R[ids_b],I[ids_b],WY[ids_b]),WY[ids_b]);loss.backward()
                        nn.utils.clip_grad_norm_(model.parameters(),1.);optim.step()
                    model.eval()
                    with torch.no_grad(): loss_cal=float(nn.functional.binary_cross_entropy_with_logits(model(R[wc],I[wc],WY[wc]),WY[wc]))
                    if loss_cal<best: best=loss_cal; stale=0; saved={k:v.detach().cpu().clone() for k,v in model.state_dict().items()}
                    else: stale+=1
                    if stale>=3: break
                model.load_state_dict(saved);model.eval()
                # Exact marginalization of the four possible first-two outcome branches.
                with torch.no_grad():
                    h0=model.encoder(R[wv]); mixture=torch.zeros(len(wv),device=device)
                    for o0 in [0.,1.]:
                        p0=torch.sigmoid(model.predict(h0,I[wv,0])); h1=model.step(h0,I[wv,0],torch.full_like(p0,o0))
                        for o1 in [0.,1.]:
                            p1=torch.sigmoid(model.predict(h1,I[wv,1]));h2=model.step(h1,I[wv,1],torch.full_like(p1,o1))
                            p2=torch.sigmoid(model.predict(h2,I[wv,2]))
                            mixture+=(p0 if o0 else 1-p0)*(p1 if o1 else 1-p1)*p2
                    prob=mixture.cpu().numpy()
                stats[name+".step3"]=binary_metrics(prob,y[wi[wv,2]])
                predictions.extend({"model":name+".step3","user":int(windows[i]["user"]),"event":records[wi[i,2]]["event"],"prob":float(p),"y":float(y[wi[i,2]])} for i,p in zip(wv,prob))
                torch.save({"state_dict":saved,"root_mean":rm,"root_std":rs,"factor_id":space.id},out/f"{name}.pt")
            # Analytic model on exactly the same windows, no intervening actual labels.
            analytic=[]; model=models["X1"]
            for index in wv:
                w=windows[index]; inds=w["indices"]; branches=[(1.,w["P"],w["u"])]
                for t in range(3):
                    item=records[inds[t]]["item"];v=V[item]; new=[]; marginal=0.
                    for weight,P,u in branches:
                        m=float(u@v);z=P@v;l=float(v@z);norm=np.linalg.norm(u)*np.linalg.norm(v)
                        raw=np.r_[u,v,u*v,m,m/norm if norm else 0.,float(np.linalg.norm(u)==0),l]
                        with torch.no_grad(): q=float(torch.sigmoid(model(torch.tensor((raw-mean[:n1])/std[:n1],device=device,dtype=torch.float32)[None,:])*calibrators["X1"][0]+calibrators["X1"][1]).item())
                        marginal+=weight*q
                        if t<2:
                            new.append((weight*(1-q),P,u));new.append((weight*q,P-4*np.outer(z,z)/(1+4*l),u+z*(5-4*m)/(1+4*l)))
                    branches=new
                analytic.append(marginal)
            prob=np.array(analytic);stats["A-analytic.step3"]=binary_metrics(prob,y[wi[wv,2]])
            predictions.extend({"model":"A-analytic.step3","user":int(windows[i]["user"]),"event":records[wi[i,2]]["event"],"prob":float(p),"y":float(y[wi[i,2]])} for i,p in zip(wv,prob))
    pd.DataFrame(predictions).to_parquet(out/"predictions.parquet",index=False)
    pd.DataFrame(calibration_rows).to_parquet(out/"calibration_rows.parquet",index=False)
    pd.DataFrame(learning).to_csv(out/"learning_curves.csv",index=False)
    pd.DataFrame({"user":users,"event":[r["event"] for r in records],"time":times,"role":roles,
                  "partition":parts,"group":np.where(world,"world","judge")}).to_parquet(out/"partitions.parquet",index=False)
    write_json(out/"summary.json",stats)
    write_json(out/"checks.json",{"world_judge_user_disjoint":not bool(set(users[:judge_start])&set(users[judge_start:])),
        "features_before_outcome":True,"factors_id":space.id,"test_evaluated":False,
        "stopping_calibration_disjoint":not bool(set(stop)&set(cal)),
        "hybrid_parameter_ratio":stats["Set20"]["parameters"]/stats["B-GRU"]["parameters"],
        "three_step_windows_total":len(windows),"three_step_validation_windows":sum(w["role"]==2 for w in windows)})
    progress({"stage":"completed"})
    complete_manifest(out,{"owner":"A06/A09/A10","evidence":"LOG","stage":"validation","config":vars(args),
        "code":code_hashes(),"environment":environment(),"device":device,"split_id":split.id,
        "data_sha256":sha(args.data),"factor_file_sha256":sha(args.factors),"wall_seconds":time.monotonic()-started,
        "limitations":["Validation only; capped users and events","H07 windows restricted to initially new pairs and strict event order",
                       "Neural multi-step probabilities are uncalibrated","Fixed 20-event history windows; no session boundary claim",
                       "World and judge share F factors but use disjoint L users"]})
if __name__=="__main__": main()
