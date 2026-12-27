"""Recover historical intensity while proving exact parity with frozen event splits."""
import json
from pathlib import Path
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from shared import ROOT, prepared, sha, write_json, finish_manifest
from prepare import split_windows


def load_events(dataset):
    data=prepared(dataset+"_LLN")
    meta=json.loads((data/"metadata.json").read_text())
    source=meta["source"]
    if dataset.startswith("VK_"):
        root=Path("/root/work/mf-mdp-official-data/data/VK-LSVD")
        event_path=Path("/root/work/mf-mdp-official-data/data/events")/(dataset+"_official.parquet")
        assert sha(event_path)==source["events_sha256"]
        table=pq.read_table(event_path)
        raw_users,raw_items,times=[table.column(k).to_numpy() for k in ("user","item","time")]
        strength=np.empty(len(times),dtype=np.float64)
        entry=source["metadata_file"];assert sha(root/entry["path"])==entry["sha256"]
        metadata=pq.read_table(root/entry["path"],columns=["item_id","duration"])
        keys,lengths=[metadata.column(k).to_numpy() for k in ("item_id","duration")]
        duration_map=np.full(int(keys.max())+1,-1,dtype=np.int32);duration_map[keys]=lengths
        cursor=0
        for entry in sorted(source["upstream_files"],key=lambda x:int(Path(x["path"]).stem.split("_")[1])):
            path=root/entry["path"];assert sha(path)==entry["sha256"]
            week=int(path.stem.split("_")[1]);offset=0
            for batch in pq.ParquetFile(path).iter_batches(batch_size=500000,columns=["user_id","item_id","timespent","dislike"]):
                a={name:batch.column(j).to_numpy(zero_copy_only=False) for j,name in enumerate(batch.schema.names)}
                duration=duration_map[a["item_id"]];spent=a["timespent"].astype(np.int32)
                keep=(duration>0)&(5*spent>=4*duration)&~a["dislike"].astype(bool)
                ids=np.flatnonzero(keep);end=cursor+len(ids)
                assert np.array_equal(a["user_id"][keep],raw_users[cursor:end])
                assert np.array_equal(a["item_id"][keep],raw_items[cursor:end])
                assert np.array_equal(week*10**9+offset+ids,times[cursor:end])
                strength[cursor:end]=np.clip(spent[keep]/duration[keep],0,1)
                cursor=end;offset+=len(batch)
            print(dataset,"matched raw week",week,flush=True)
        assert cursor==len(times)
    else:
        path=Path(source["path"]);assert sha(path)==source["sha256"]
        if dataset=="ML-1M":
            frame=pd.read_csv(path,sep="::",engine="python",names=["user","item","rating","time"])
            frame=frame.loc[frame.rating>=4].copy()
            raw_users=frame.user.to_numpy();raw_items=frame.item.to_numpy();times=frame.time.to_numpy(np.int64)
            strength=frame.rating.to_numpy(np.float64)/5
        elif dataset=="YAMBDA":
            frame=pd.read_parquet(path,columns=["uid","item_id","timestamp","played_ratio_pct"])
            frame=frame.loc[frame.played_ratio_pct>=80].dropna(subset=["uid","item_id","timestamp"])
            raw_users=frame.uid.to_numpy();raw_items=frame.item_id.to_numpy();times=frame.timestamp.to_numpy(np.int64)
            strength=np.clip(frame.played_ratio_pct.to_numpy(np.float64)/100,0,1)
        else:
            frame=pd.read_csv(path,usecols=["user_id","video_id","timestamp","watch_ratio"])
            frame=frame.loc[(frame.watch_ratio>2)&frame.timestamp.notna()].copy()
            raw_users=frame.user_id.to_numpy();raw_items=frame.video_id.to_numpy()
            times=np.rint(frame.timestamp.to_numpy(np.float64)*1000).astype(np.int64)
            strength=np.clip(frame.watch_ratio.to_numpy(np.float64),0,1)
    assert len(times)==meta["positive_events"] and np.isfinite(strength).all()
    if (data/"raw_user_ids.npy").exists():
        user_keys=np.load(data/"raw_user_ids.npy");item_keys=np.load(data/"raw_item_ids.npy")
        users=np.searchsorted(user_keys,raw_users).astype(np.int32)
        items=np.searchsorted(item_keys,raw_items).astype(np.int32)
        assert np.array_equal(user_keys[users],raw_users) and np.array_equal(item_keys[items],raw_items)
    else:
        user_keys,users=np.unique(raw_users,return_inverse=True)
        item_keys,items=np.unique(raw_items,return_inverse=True)
        users=users.astype(np.int32);items=items.astype(np.int32)
    assert len(user_keys)==meta["n_users"] and len(item_keys)==meta["n_items"]
    order=np.lexsort((times,users))
    return users[order],items[order],times[order],strength[order],meta


def main():
    root=ROOT/"data/strengths";root.mkdir(parents=True,exist_ok=True)
    for dataset in ("ML-1M","KuaiRec","YAMBDA","VK_UP","VK_IP"):
        if all((root/(dataset+"_"+p)/"manifest.json").exists() for p in ("LLN","GTS")):
            continue
        users,items,times,strength,meta=load_events(dataset)
        for protocol in ("LLN","GTS"):
            condition=dataset+"_"+protocol;out=root/condition
            out.mkdir(exist_ok=False)
            original=prepared(condition)
            window,cutoff=split_windows(users,times,meta["n_users"],protocol,dataset.startswith("VK_"))
            expected=json.loads((original/"metadata.json").read_text())
            assert cutoff==expected["cutoff"]
            checks={}
            for label,code in (("history",0),("valid",1),("test",2)):
                mask=window==code
                assert np.array_equal(items[mask],np.load(original/(label+"_items.npy"),mmap_mode="r"))
                offsets=np.r_[0,np.cumsum(np.bincount(users[mask],minlength=meta["n_users"]))]
                assert np.array_equal(offsets,np.load(original/(label+"_offsets.npy")))
                checks[label]=int(mask.sum())
                if label!="test":np.save(out/(label+"_strength.npy"),strength[mask])
            train=strength[window==0];mu=float(train.mean())
            assert mu>0
            np.save(out/"popularity.npy",np.bincount(items[window==0],minlength=meta["n_items"]))
            write_json(out/"metadata.json",dict(condition=condition,train_mean=mu,
                train_min=float(train.min()),train_max=float(train.max()),train_sd=float(train.std()),
                constant=bool(train.min()==train.max()),event_parity=checks,
                input_manifest_sha256=sha(original/"manifest.json"),source_sha256=sha(__file__),
                rule="rating/5 or clipped[0,1] listen/watch ratio; normalize with train mean only"))
            finish_manifest(out)
            print(condition,"exact event parity",checks,"mean",mu,flush=True)
        del users,items,times,strength
    print("All intensity histories reconstructed with exact split parity",flush=True)


if __name__=="__main__":
    main()
