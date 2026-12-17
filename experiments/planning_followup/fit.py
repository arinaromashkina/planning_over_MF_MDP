"""Rolling-window MF selection using exact validation fold-in and GPU ALS."""
import argparse
from pathlib import Path
import time
import numpy as np
import scipy.sparse as sp
from shared import ROOT, PROFILES, CHECKPOINTS, Prepared, prepared, sha, write_json, finish_manifest, sources
from backend import confidences, make_model, host_factors, objective, item_residual
from train import evaluate


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--condition',required=True);p.add_argument('--profile',type=int,required=True)
    p.add_argument('--seed',type=int,default=0);p.add_argument('--epochs',type=int,default=80)
    p.add_argument('--fit-only',action='store_true');p.add_argument('--output',type=Path,required=True)
    args=p.parse_args();out=args.output;out.mkdir(parents=True,exist_ok=False)
    data=Prepared(prepared(args.condition));counts=sp.load_npz(data.path/'train.npz')
    d,alpha,reg=PROFILES[args.profile];C=confidences(counts,alpha)
    users=data.arrays['valid_users'];popularity=np.asarray(counts.sum(0)).ravel()
    write_json(out/'config.json',{'condition':args.condition,'profile':args.profile,'fit_only':args.fit_only,
        'mf':{'factors':d,'alpha':alpha,'reg':reg,'seed':args.seed,'max_epochs':args.epochs},
        'users':users.tolist(),'input_manifest_sha256':sha(data.path/'manifest.json'),'sources':sources()})
    model=make_model(counts.shape,d,alpha,reg,args.seed,True,64);model.iterations=args.epochs
    curve=[];best=None;start=time.monotonic()
    def callback(index,seconds,loss):
        nonlocal best
        epoch=index+1
        write_json(out/'status.json',{'stage':'training','epoch':epoch})
        if epoch not in CHECKPOINTS and epoch!=args.epochs:return
        U,V=host_factors(model)
        assert np.isfinite(U).all() and np.isfinite(V).all()
        row={'epoch':epoch,'loss':float(loss),'seconds':seconds}
        if epoch in (10,args.epochs):
            row['residual']=item_residual(C,U,V,reg);row['independent_loss']=objective(C,U,V,reg)
            assert row['residual']['max']<.002
            assert abs(row['independent_loss']-loss)<max(1e-6,.003*abs(loss))
        if not args.fit_only:
            directory=out/f'epoch{epoch}';directory.mkdir()
            row['metrics']=evaluate(V,C,data,users,popularity,reg,directory)
            finish_manifest(directory)
            if best is None or row['metrics']['static_dot']['ndcg']>best['metrics']['static_dot']['ndcg']:
                best=row;np.save(out/'best_factors.npy',V)
        elif epoch==args.epochs:np.save(out/'best_factors.npy',V)
        curve.append(row);write_json(out/'curve.json',curve)
    model.fit(C,show_progress=False,callback=callback)
    write_json(out/'selection.json',best or {'epoch':args.epochs})
    write_json(out/'status.json',{'stage':'completed','elapsed_s':time.monotonic()-start})
    finish_manifest(out)


if __name__=='__main__':main()
