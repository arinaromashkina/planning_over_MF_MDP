"""Independent recomputation of response metrics from saved predictions."""
from __future__ import annotations
import argparse
from pathlib import Path
import json
import numpy as np
import pandas as pd
from common import sha, write_json


def main():
    parser=argparse.ArgumentParser();parser.add_argument("run");args=parser.parse_args();out=Path(args.run)
    manifest=json.loads((out/"manifest.json").read_text())
    assert manifest["status"]=="completed"
    for row in manifest["outputs"]:assert sha(out/row["path"])==row["sha256"]
    predictions=pd.read_parquet(out/"predictions.parquet");summary=json.loads((out/"summary.json").read_text())
    errors=[];rows=[]
    for name,frame in predictions.groupby("model"):
        assert not frame.duplicated(["user","event"]).any()
        p=frame.prob.to_numpy();y=frame.y.to_numpy();clipped=np.maximum(1e-7,np.minimum(1-1e-7,p))
        assert np.isfinite(p).all() and np.all((p>=0)&(p<=1))
        assert set(np.unique(y)) <= {0.,1.}
        losses=-(y*np.log(clipped)+(1-y)*np.log(1-clipped));brier=(p-y)**2
        ece=0.
        for low,high in zip(np.arange(10)/10,np.arange(1,11)/10):
            selected=(p>=low)&((p<high) if high<1 else (p<=high))
            if selected.any():ece+=selected.mean()*abs(p[selected].mean()-y[selected].mean())
        errors.extend([abs(losses.mean()-summary[name]["logloss"]),abs(brier.mean()-summary[name]["brier"]),
                       abs(ece-summary[name]["ece"])])
        per_user=frame.assign(logloss=losses,brier=brier).groupby("user")[["logloss","brier"]].mean()
        rows.append({"model":name,"n_users":len(per_user),"n_events":len(frame),
                     "user_macro_logloss":float(per_user.logloss.mean()),"event_logloss":float(losses.mean()),
                     "user_macro_brier":float(per_user.brier.mean())})
    assert max(errors)<1e-6
    pd.DataFrame(rows).to_csv(out/"user_macro_metrics.csv",index=False)
    checks=json.loads((out/"checks.json").read_text());assert checks["world_judge_user_disjoint"]
    if (out/"partitions.parquet").exists():
        partition=pd.read_parquet(out/"partitions.parquet")
        assert not partition.duplicated(["user","event"]).any()
        assert set(partition.role)<= {1,2}
        assert set(partition[partition.group=="world"].user).isdisjoint(set(partition[partition.group=="judge"].user))
        for _,frame in partition.groupby("user"):
            assert frame.groupby("time").partition.nunique().max()==1
            ordered=frame.sort_values("time").partition.to_numpy()
            assert np.all(np.diff(ordered)>=0)
        calibration=pd.read_parquet(out/"calibration_rows.parquet")
        assert set(calibration.event).isdisjoint(set(predictions.event))
        assert checks["stopping_calibration_disjoint"]
    result={"status":"passed","prediction_rows":len(predictions),"max_metric_error":max(errors),
            "J0_calibration_gate":summary["J0"]["ece"]<=.05,
            "scope":"Artifact integrity, user-disjointness and independent logloss/Brier recomputation"}
    write_json(out/"verification.json",result);print(result)


if __name__=="__main__":main()
