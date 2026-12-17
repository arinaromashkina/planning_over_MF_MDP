"""Predeclared rolling windows; no evaluation or outcome-driven boundary selection."""
from pathlib import Path
import numpy as np
import pandas as pd
import scipy.sparse as sp
from shared import ROOT, prepared, sha, write_json, finish_manifest, sources
import json

WINDOWS={'W1':(.5,.6,.7),'W2':(.7,.8,.9)}


def assign(times, cutoffs):
    a,b,c=cutoffs
    assert a<b<c
    return np.where(times<=a,0,np.where(times<=b,1,np.where(times<=c,2,3))).astype(np.int8)


def main():
    for dataset in ('ML-1M','KuaiRec'):
        prior=json.loads((prepared(dataset+'_GTS')/'metadata.json').read_text())
        source=prior['source'];path=Path(source['path'])
        assert sha(path)==source['sha256']
        if dataset=='ML-1M':
            frame=pd.read_csv(path,sep='::',engine='python',names=['user','item','rating','time'])
            frame=frame.loc[frame.rating>=4,['user','item','time']]
        else:
            frame=pd.read_csv(path,usecols=['user_id','video_id','timestamp','watch_ratio'])
            frame=frame.loc[(frame.watch_ratio>2)&frame.timestamp.notna(),['user_id','video_id','timestamp']].copy()
            frame.columns=['user','item','time']
            frame['time']=np.rint(frame.time.to_numpy()*1000).astype(np.int64)
        raw_u,u=np.unique(frame.user.to_numpy(),return_inverse=True)
        raw_i,i=np.unique(frame.item.to_numpy(),return_inverse=True)
        times=frame.time.to_numpy(dtype=np.int64)
        order=np.lexsort((times,u));u=u[order].astype(np.int32);i=i[order].astype(np.int32);times=times[order]
        assert len(u)==prior['positive_events']
        for name,quantiles in WINDOWS.items():
            condition=dataset+'_'+name;out=ROOT/'data/prepared'/condition
            out.mkdir(parents=True,exist_ok=False)
            cuts=np.quantile(times,quantiles).astype(np.int64)
            window=assign(times,cuts);counts={};ranges={}
            for label,code in (('history',0),('valid',1),('test',2)):
                mask=window==code
                counts[label]=np.bincount(u[mask],minlength=len(raw_u))
                np.save(out/(label+'_offsets.npy'),np.r_[0,np.cumsum(counts[label])])
                np.save(out/(label+'_items.npy'),i[mask])
                np.save(out/(label+'_times.npy'),times[mask])
                ranges[label]=[int(times[mask].min()),int(times[mask].max())]
            assert ranges['history'][1]<ranges['valid'][0]<=ranges['valid'][1]<ranges['test'][0]
            mask=window==0
            train=sp.csr_matrix((np.ones(int(mask.sum())),(u[mask],i[mask])),shape=(len(raw_u),len(raw_i)))
            train.sort_indices();sp.save_npz(out/'train.npz',train,compressed=False)
            pool=np.flatnonzero(np.asarray(train.sum(0)).ravel()>0)
            np.save(out/'pool.npy',pool)
            eligible={}
            for label in ('valid','test'):
                users=np.flatnonzero((counts['history']>=3)&(counts[label]>0))
                np.save(out/(label+'_users.npy'),users);eligible[label]=len(users)
            np.save(out/'raw_user_ids.npy',raw_u);np.save(out/'raw_item_ids.npy',raw_i)
            write_json(out/'metadata.json',{'dataset':dataset,'protocol':name,'condition':condition,
                'n_users':len(raw_u),'n_items':len(raw_i),'candidate_items':len(pool),
                'eligible':eligible,'source':source,'quantiles':quantiles,'cutoffs':cuts.tolist(),
                'time_ranges':ranges,'event_counts':{k:int(v.sum()) for k,v in counts.items()},
                'excluded_later_events':int((window==3).sum()),'sources':sources(),
                'targets':'all distinct heldout positives; no target removal for cold/seen items'})
            finish_manifest(out)
            print(condition,eligible,ranges,flush=True)


if __name__=='__main__':main()
