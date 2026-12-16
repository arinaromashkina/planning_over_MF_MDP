"""Build a live validation report from independently verified stage-two outputs."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from datetime import datetime, timezone
import numpy as np
import pandas as pd
from common import write_json, sha


def md_table(frame):
    if frame.empty: return "No verified results yet."
    fmt=lambda x:"not estimable" if pd.isna(x) else f"{x:.6f}" if isinstance(x,float) else str(x)
    return "\n".join(["| "+" | ".join(frame.columns)+" |","| "+" | ".join(["---"]*len(frame.columns))+" |",
                      *["| "+" | ".join(map(fmt,row))+" |" for row in frame.itertuples(index=False,name=None)]])


def paired(frame,method,control,metric):
    pivot=frame.pivot(index=["seed","user"],columns="model",values=metric)
    if method not in pivot or control not in pivot:return None
    paired=pivot[[method,control]].dropna()
    if paired.empty:return None
    difference=(paired[method]-paired[control]).groupby("user").mean().to_numpy()
    if len(difference)<2:
        return {"method":method,"control":control,"metric":metric,"delta":float(difference.mean()),
                "ci_low":None,"ci_high":None,"users":len(difference),
                "seeds":len(paired.index.get_level_values("seed").unique())}
    rng=np.random.default_rng(2026); estimates=[]
    for _ in range(10):
        estimates.extend(difference[rng.integers(len(difference),size=(1000,len(difference)))].mean(1))
    return {"method":method,"control":control,"metric":metric,"delta":float(difference.mean()),
            "ci_low":float(np.quantile(estimates,.025)),"ci_high":float(np.quantile(estimates,.975)),
            "users":len(difference),"seeds":len(paired.index.get_level_values("seed").unique())}


def main():
    p=argparse.ArgumentParser();p.add_argument("--batch",required=True);args=p.parse_args()
    batch=Path(args.batch);out=batch/"report";out.mkdir(exist_ok=True)
    plan=json.loads((batch/"plan.json").read_text())
    inventory=[];world=[];policies=[];calibration=[]
    for job in plan["jobs"]:
        run=batch/job["id"]; verification=run/"verification.json"
        if not verification.exists():continue
        v=json.loads(verification.read_text())
        if v.get("status")!="passed":continue
        m=json.loads((run/"manifest.json").read_text());cfg=m["config"]
        kind=job["id"].split("_",1)[0]
        inventory.append({"run":job["id"],"kind":kind,"dataset":cfg["dataset"],"protocol":cfg["protocol"],"seed":cfg["seed"],"seconds":m["wall_seconds"]})
        if kind=="world":
            f=pd.read_parquet(run/"predictions.parquet");prob=f.prob.clip(1e-7,1-1e-7)
            f["logloss"]=-f.y*np.log(prob)-(1-f.y)*np.log(1-prob)
            f=f.groupby(["model","user"],as_index=False).logloss.mean()
            f["seed"]=cfg["seed"];f["protocol"]=cfg["protocol"];world.append(f)
            summary=json.loads((run/"summary.json").read_text())
            for name in ["J0","J1"]:
                s=summary[name];calibration.append({"protocol":cfg["protocol"],"seed":cfg["seed"],"model":name,
                    "ece":s["ece"],"logloss":s["logloss"],"raw_logloss":s["raw"]["logloss"],"events":s["n"],"gate":s["ece"]<=.05})
        else:
            f=pd.read_parquet(run/"metrics.parquet").rename(columns={"method_id":"model","user_key":"user"})
            f["kind"]=kind;f["dataset"]=cfg["dataset"];f["protocol"]=cfg["protocol"];policies.append(f)
    inv=pd.DataFrame(inventory);inv.to_csv(out/"inventory.csv",index=False)
    state=json.loads((batch/"status.json").read_text())
    completed=state.get("stage")=="completed"
    heading="# Expanded study: completed validation results" if completed else "# Expanded study: live validation results"
    blocks=[heading,f"Verified runs: {len(inv)} / {len(plan['jobs'])}.",
            "All results use V only. Factors are fixed at seed 17; repeated seeds vary model training/sampling. Intervals are nominal descriptive paired-user bootstrap intervals, not confirmatory tests."]
    if completed:
        finish=datetime.fromtimestamp(state["updated_at"],timezone.utc).isoformat()
        blocks.insert(2,f"Queue completed at {finish}; elapsed {state['elapsed_seconds']/60:.1f} minutes. All child and verification exits were zero. No jobs remain active in this queue.")
    if (out/"interpretation.md").exists():
        blocks.insert(3,"[Interpretation and limitations](interpretation.md)")
    contrasts=[]
    if world:
        f=pd.concat(world,ignore_index=True);f.to_csv(out/"world_user_metrics.csv",index=False)
        summary=f.groupby(["protocol","model"],as_index=False).logloss.mean()
        summary.to_csv(out/"world_summary.csv",index=False);blocks.extend(["## World models",md_table(summary)])
        for protocol,g in f.groupby("protocol"):
            for method,control in [("X1","X0"),("X2-fresh","X1-fresh"),("B-GRU","X1"),("B-GRU","Set20"),("B-GRU","B-shuffle"),("A-analytic.step3","C-neural.step3")]:
                result=paired(g,method,control,"logloss")
                if result:contrasts.append({"kind":"world","dataset":"KuaiRec","protocol":protocol,**result})
        c=pd.DataFrame(calibration);c.to_csv(out/"judge_calibration.csv",index=False)
        blocks.extend(["## Judge calibration",md_table(c),"J0 is primary. J1 cannot replace a failed J0 post hoc. Passing observed-exposure calibration alone does not establish simulator transfer."])
    if policies:
        f=pd.concat(policies,ignore_index=True)
        summary=f.groupby(["kind","dataset","protocol","model"],as_index=False)[["recall","ndcg"]].mean()
        summary.to_csv(out/"policy_summary.csv",index=False);blocks.extend(["## LIST quality",md_table(summary)])
        for (kind,dataset,protocol),g in f.groupby(["kind","dataset","protocol"]):
            pairs=[("GRPO-R6","SFT"),("GRPO-R6","SFT-extra"),("GRPO-R6","REINFORCE-R6"),("GRPO-R6","Static-dot"),("GRPO-R6","Static-cos")] if kind=="grpo" else [("binary","optimistic"),("C3.PlanK-study","C3.plan1_cos")]
            for method,control in pairs:
                for metric in ["recall","ndcg"]:
                    result=paired(g,method,control,metric)
                    if result:contrasts.append({"kind":kind,"dataset":dataset,"protocol":protocol,**result})
    c=pd.DataFrame(contrasts);c.to_csv(out/"contrasts.csv",index=False)
    blocks.extend(["## Paired contrasts",md_table(c),
                   "A user-bootstrap interval is not estimable with one independent user. In particular, the LLN third-step comparison has two windows from one user and cannot support an inferential conclusion. Intervals also condition on the fixed item factors and the three fitted seeds.",
                   "## Verified inventory",md_table(inv)])
    (out/"findings.md").write_text("\n\n".join(blocks)+"\n")
    write_json(out/"coverage.json",{"verified":len(inv),"planned":len(plan["jobs"]),"test_evaluated":False})
    write_json(out/"report_provenance.json",{"reporter_sha256":sha(__file__),"plan_sha256":sha(batch/"plan.json"),
               "generated_at_utc":datetime.now(timezone.utc).isoformat(),"scientific_outputs_modified":False})
    print(f"Report: {len(inv)}/{len(plan['jobs'])} verified runs")


if __name__=="__main__":main()
