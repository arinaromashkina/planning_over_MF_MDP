"""Validation pilot for X0/X1/X2, GRU/Set20, and neural dynamics.

Models share F factors. L/world trains; its last 15% windows calibrate. An
independent L/judge model is saved and evaluated, never exposed to a policy.
H07 pilot uses disjoint three-event windows with initially new pairs.
"""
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


def prepare(split, space, item_map, role, max_users, max_events):
    e = split.events; records = []; windows = []
    eligible = [u for u in split.user_rows if training_role(e.dataset, u) == role]
    rng = np.random.default_rng(2026)
    selected = sorted(rng.choice(eligible, min(max_users, len(eligible)), replace=False).tolist())
    for user in selected:
        rows = split.user_rows[user]
        frows = rows[split.roles[rows] == 0]
        hist, strength = history_for_root(e, frows, item_map)
        state = space.from_history(hist, Confidence("C3"))
        context = [(item_map[int(e.item[r])], float(e.positive[r])) for r in frows if int(e.item[r]) in item_map][-20:]
        for window_role in [1, 2]:
            stream = rows[split.roles[rows] == window_role]
            eligible_stream = [int(r) for r in stream if int(e.item[r]) in item_map]
            capture = set(eligible_stream[:max_events])
            sequence = []
            # Replay every L event so V starts from the complete observed prefix.
            for start in range(0, len(stream)):
                r = int(stream[start]); key = int(e.item[r])
                if key not in item_map:
                    sequence = []
                    continue
                item = item_map[key]
                # All tied events see the same pre-group MF state and context.
                if start == 0 or e.time[r] != e.time[stream[start - 1]]:
                    group_state = state; group_context = list(context)
                if r in capture:
                    ids = np.full(20, -1, np.int32); outcomes = np.zeros(20, np.float32)
                    for j, (i, o) in enumerate(group_context):
                        ids[j], outcomes[j] = i, o
                    old = group_state.pairs.get(item, Pair(1, 0))
                    record = {"x": features(space, group_state, item), "y": float(e.positive[r]),
                              "item": item, "context_ids": ids, "context_y": outcomes,
                              "length": len(group_context), "user": user, "event": r,
                              "role": window_role, "fresh": old == Pair(1, 0)}
                    idx = len(records); records.append(record)
                    if not sequence:
                        root_u, root_P = group_state.u.copy(), group_state.P.copy()
                    sequence.append(idx)
                    if len(sequence) == 3:
                        rr = [records[i] for i in sequence]
                        # Tied groups have no strict intermediate outcome order.
                        if all(x["fresh"] for x in rr) and len({x["item"] for x in rr}) == 3 and len(set(e.time[x["event"]] for x in rr)) == 3:
                            windows.append({"indices": sequence, "u": root_u, "P": root_P, "user": user, "role": window_role})
                        sequence = []
                if e.positive[r]:
                    old = state.pairs.get(item, Pair(1, 0))
                    state = space.commit(state, space.preview(state, item, Confidence("C3").positive(old)))
                context = (context + [(item, float(e.positive[r]))])[-20:]
                if window_role == 2 and start >= max_events and not any(int(x) in capture for x in stream[start+1:start+2]):
                    break
    return records, windows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", required=True); parser.add_argument("--dataset", default="KuaiRec")
    parser.add_argument("--protocol", choices=["LLN", "GTS"], default="GTS")
    parser.add_argument("--factors", required=True); parser.add_argument("--out", required=True)
    parser.add_argument("--max-users", type=int, default=48); parser.add_argument("--max-events", type=int, default=120)
    parser.add_argument("--epochs", type=int, default=20); parser.add_argument("--seed", type=int, default=17)
    args = parser.parse_args(); out = Path(args.out); out.mkdir(parents=True, exist_ok=False)
    torch.manual_seed(args.seed); torch.set_num_threads(1); rng = np.random.default_rng(args.seed)
    started = time.monotonic(); device = "cuda" if torch.cuda.is_available() else "cpu"
    write_json(out / "status.json", {"stage": "preparing_features", "device": device})
    e = load_events(args.data, args.dataset); split = split_events(e, args.protocol)
    factor = np.load(args.factors); V, keys = factor["V"], factor["items"]
    space = FactorSpace(V, .1, keys); item_map = {int(i): j for j, i in enumerate(keys)}
    records, windows = prepare(split, space, item_map, "world", args.max_users, args.max_events)
    judge_records, _ = prepare(split, space, item_map, "judge", max(16, args.max_users // 2), args.max_events)
    judge_start = len(records); records.extend(judge_records)
    x = np.stack([r["x"] for r in records]); y = np.array([r["y"] for r in records], np.float32)
    ids = np.stack([r["context_ids"] for r in records]); context_y = np.stack([r["context_y"] for r in records])
    context = np.concatenate([V[ids.clip(min=0)], context_y[..., None]], axis=-1).astype(np.float32)
    context[ids < 0] = 0
    lengths = np.array([r["length"] for r in records]); fresh = np.array([r["fresh"] for r in records])
    roles = np.array([r["role"] for r in records]); users = np.array([r["user"] for r in records])
    train_mask = (roles == 1) & (np.arange(len(records)) < judge_start); calibration = np.zeros(len(records), bool)
    for user in np.unique(users):
        indices = np.flatnonzero((users == user) & (roles == 1))
        calibration[indices[int(.85 * len(indices)):]] = True
    train = np.flatnonzero(train_mask & ~calibration)
    cal = np.flatnonzero(train_mask & calibration)
    valid = np.flatnonzero((roles == 2) & (np.arange(len(records)) < judge_start))
    if not len(train) or not len(cal) or not len(valid) or len(np.unique(y[train])) != 2:
        raise ValueError("Insufficient binary train/calibration/validation events")
    mean, std = x[train].mean(0), np.maximum(x[train].std(0), 1e-5)
    X = torch.tensor((x-mean)/std, dtype=torch.float32, device=device)
    Y = torch.tensor(y, device=device); H = torch.tensor(context, device=device)
    Len = torch.tensor(lengths, device=device)
    d = V.shape[1]; n0, n1, n2 = 3*d+3, 3*d+4, 3*d+5
    predictions = []; learning = []; models = {}; temperatures = {}; stats = {}
    def forward(model, idx, n):
        return model(X[idx, :n], H[idx], Len[idx]) if isinstance(model, Hybrid) else model(X[idx, :n])
    definitions = [("X0", Response(n0), n0, train, cal, valid),
                   ("X1", Response(n1), n1, train, cal, valid),
                   ("X1-fresh", Response(n1), n1, train[fresh[train]], cal[fresh[cal]], valid[fresh[valid]]),
                   ("X2-fresh", Response(n2), n2, train[fresh[train]], cal[fresh[cal]], valid[fresh[valid]]),
                   ("B-GRU", Hybrid(n1, d, "gru"), n1, train, cal, valid),
                   ("Set20", Hybrid(n1, d, "set"), n1, train, cal, valid)]
    jt = np.flatnonzero((roles == 1) & (np.arange(len(records)) >= judge_start) & ~calibration)
    jc = np.flatnonzero((roles == 1) & (np.arange(len(records)) >= judge_start) & calibration)
    definitions.append(("J0", Response(n0, width=32), n0, jt, jc, valid))
    for name, model, n, tr, ca, va in definitions:
        if min(len(tr),len(ca),len(va)) == 0:
            continue
        write_json(out / "status.json", {"stage": "training", "model": name})
        model = model.to(device); optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
        best, stale, saved = float("inf"), 0, None
        for epoch in range(args.epochs):
            model.train(); permutation = rng.permutation(tr)
            for start in range(0, len(permutation), 512):
                idx = permutation[start:start+512]; optimizer.zero_grad()
                loss = nn.functional.binary_cross_entropy_with_logits(forward(model, idx, n), Y[idx])
                loss.backward(); nn.utils.clip_grad_norm_(model.parameters(), 1.); optimizer.step()
            model.eval()
            with torch.no_grad():
                loss_cal = float(nn.functional.binary_cross_entropy_with_logits(forward(model, ca, n), Y[ca]))
            learning.append({"model": name, "epoch": epoch, "calibration_logloss": loss_cal})
            if loss_cal < best:
                best, stale = loss_cal, 0
                saved = {k:v.detach().cpu().clone() for k,v in model.state_dict().items()}
            else:
                stale += 1
                if stale >= 3: break
        model.load_state_dict(saved); model.eval()
        with torch.no_grad():
            cal_logits = forward(model, ca, n)
            temps = np.geomspace(.5, 3., 25)
            temperature = float(temps[np.argmin([float(nn.functional.binary_cross_entropy_with_logits(cal_logits / t, Y[ca])) for t in temps])])
            prob = torch.sigmoid(forward(model, va, n) / temperature).cpu().numpy()
        stats[name] = {**binary_metrics(prob, y[va]), "temperature": temperature,
                       "parameters": sum(p.numel() for p in model.parameters()), "train_rows": len(tr)}
        models[name] = model; temperatures[name] = temperature
        torch.save({"state_dict": saved, "mean": mean, "std": std, "temperature": temperature,
                    "feature_dim": n, "factor_id": space.id, "model_id": name}, out / f"{name}.pt")
        predictions.extend({"model": name,"user":int(users[i]),"event":records[i]["event"],"prob":float(p),"y":float(y[i])} for i,p in zip(va,prob))
        print(name, stats[name], flush=True)
    # Learned dynamics receives the same initial u,P and then only simulated/observed outcomes.
    wi = np.array([w["indices"] for w in windows], dtype=int)
    if len(wi):
        wr = np.array([np.concatenate([w["u"], w["P"][np.tril_indices(d)]]) for w in windows])
        wt = np.flatnonzero(np.all(np.isin(wi, train), axis=1)); wc = np.flatnonzero(np.all(np.isin(wi, cal), axis=1)); wv = np.flatnonzero(np.all(np.isin(wi, valid), axis=1))
        if min(len(wt),len(wc),len(wv)):
            rm, rs = wr[wt].mean(0), np.maximum(wr[wt].std(0), 1e-5)
            R = torch.tensor((wr-rm)/rs,dtype=torch.float32,device=device)
            I = torch.tensor(V[np.array([[records[i]["item"] for i in inds] for inds in wi])],dtype=torch.float32,device=device)
            WY = Y[wi]
            for name, static in [("C-neural",False),("C-static",True)]:
                model=NeuralWorld(d,static=static).to(device); optim=torch.optim.AdamW(model.parameters(),lr=1e-3)
                best=float("inf"); stale=0; saved=None
                for epoch in range(args.epochs):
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
                        with torch.no_grad(): q=float(torch.sigmoid(model(torch.tensor((raw-mean[:n1])/std[:n1],device=device,dtype=torch.float32)[None,:])/temperatures["X1"]).item())
                        marginal+=weight*q
                        if t<2:
                            new.append((weight*(1-q),P,u));new.append((weight*q,P-4*np.outer(z,z)/(1+4*l),u+z*(5-4*m)/(1+4*l)))
                    branches=new
                analytic.append(marginal)
            prob=np.array(analytic);stats["A-analytic.step3"]=binary_metrics(prob,y[wi[wv,2]])
            predictions.extend({"model":"A-analytic.step3","user":int(windows[i]["user"]),"event":records[wi[i,2]]["event"],"prob":float(p),"y":float(y[wi[i,2]])} for i,p in zip(wv,prob))
    pd.DataFrame(predictions).to_parquet(out/"predictions.parquet",index=False)
    pd.DataFrame(learning).to_csv(out/"learning_curves.csv",index=False)
    write_json(out/"summary.json",stats)
    write_json(out/"checks.json",{"world_judge_user_disjoint":not bool(set(users[:judge_start])&set(users[judge_start:])),
        "features_before_outcome":True,"factors_id":space.id,"test_evaluated":False})
    write_json(out/"status.json",{"stage":"completed"})
    complete_manifest(out,{"owner":"A06/A09/A10","evidence":"LOG","stage":"validation","config":vars(args),
        "code":code_hashes(),"environment":environment(),"device":device,"split_id":split.id,
        "factor_file_sha256":sha(args.factors),"wall_seconds":time.monotonic()-started,
        "limitations":["Validation pilot, one seed, capped users and events","H07 windows restricted to initially new pairs",
                       "Neural multi-step probabilities are uncalibrated","Set20 and GRU parameter counts reported, not matched",
                       "Early stopping and temperature use the same internal calibration holdout"]})
if __name__ == "__main__": main()
