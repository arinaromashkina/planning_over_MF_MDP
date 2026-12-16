"""Rebuild an explicitly interim research report from verified artifacts only."""
from __future__ import annotations
import argparse
from pathlib import Path
import json
import csv
import numpy as np
import pandas as pd
from mf_mdp.study.metrics import paired_bootstrap
from common import write_json,sha


def md_table(frame):
    columns=list(frame.columns)
    rows=["| " + " | ".join(columns) + " |", "| " + " | ".join(["---"]*len(columns)) + " |"]
    for row in frame.itertuples(index=False,name=None):
        rows.append("| "+" | ".join(f"{v:.6f}" if isinstance(v,(float,np.floating)) else str(v) for v in row)+" |")
    return "\n".join(rows)


def contrast(frame,method,control,metric="recall",reverse=False):
    subset=frame[frame.method_id.isin([method,control])]
    pivot=subset.pivot(index=["user_key","seed"],columns="method_id",values=metric)
    if len(pivot)==0 or pivot.isna().any().any():raise ValueError("Missing paired predictions")
    d=pivot[method]-pivot[control]
    if reverse:d=-d
    result=paired_bootstrap(d.groupby("user_key").mean().to_numpy())
    result.update(method=method,control=control,metric=metric,method_value=float(pivot[method].mean()),
                  control_value=float(pivot[control].mean()),seeds=int(subset.seed.nunique()))
    return result


def main():
    parser=argparse.ArgumentParser();parser.add_argument("--root",default="outputs/study")
    parser.add_argument("--out",default="research/report");args=parser.parse_args()
    root=Path(args.root);out=Path(args.out);(out/"tables").mkdir(parents=True,exist_ok=True)
    frames=[];inventory=[];run_links=[];root_metadata=[]
    for manifest_path in sorted(root.glob("**/manifest.json")):
        folder=manifest_path.parent
        if not (folder/"verification.json").exists():continue
        m=json.loads(manifest_path.read_text());v=json.loads((folder/"verification.json").read_text())
        if m.get("owner")!="A05" or m.get("status")!="completed" or v.get("status")!="passed":continue
        cfg=m["config"];frame=pd.read_parquet(folder/"metrics.parquet")
        frame["dataset"]=cfg["dataset"];frame["protocol"]=cfg["protocol"];frame["run_id"]=folder.name
        frames.append(frame);meta=pd.read_parquet(folder/"roots.parquet")
        meta["dataset"]=cfg["dataset"];meta["protocol"]=cfg["protocol"];root_metadata.append(meta)
        inventory.append({"dataset":cfg["dataset"],"protocol":cfg["protocol"],"seed":cfg["seed"],"users":m["n_roots"],"seconds":m["wall_seconds"],"path":str(folder),"manifest_sha256":sha(manifest_path)})
    data=pd.concat(frames,ignore_index=True);metadata=pd.concat(root_metadata,ignore_index=True)
    pd.DataFrame(inventory).to_csv(out/"tables/run_inventory.csv",index=False)
    grouped=data.groupby(["dataset","protocol","method_id","seed"])[["recall","ndcg"]].mean().reset_index()
    summary=grouped.groupby(["dataset","protocol","method_id"])[["recall","ndcg"]].agg(["mean","std"]).reset_index()
    summary.columns=["_".join(x).strip("_") for x in summary.columns]
    summary.to_csv(out/"tables/confidence_summary.csv",index=False)
    comparisons=[]
    pairs={"H00a":("C3.static_cos.common_root","C3.static_dot.common_root"),
           "H00b":("C3.plan1_cos.common_root","C3.static_cos.common_root"),
           "H01":("C1.static_cos.common_root","C0.static_cos.common_root"),
           "H02a":("C2.static_cos.common_root","C1.static_cos.common_root"),
           "H02b":("C3.static_cos.common_root","C3-bin.static_cos.common_root"),
           "H02c":("C4.static_cos.common_root","C3.static_cos.common_root")}
    for (dataset,protocol),frame in data.groupby(["dataset","protocol"]):
        for hypothesis,(method,control) in pairs.items():
            subset=frame;verdict="descriptive"
            if hypothesis=="H02b":
                users=metadata[(metadata.dataset==dataset)&(metadata.protocol==protocol)&metadata.repeat_positive].user_key.unique()
                if len(users):subset=frame[frame.user_key.isin(users)]
                else:verdict="structural_tie"
            result=contrast(subset,method,control)
            comparisons.append({"dataset":dataset,"protocol":protocol,"hypothesis":hypothesis,"verdict":verdict,**result})
    comparisons=pd.DataFrame(comparisons);comparisons.to_csv(out/"tables/confidence_contrasts.csv",index=False)
    extra_tables={}
    for name in ["grpo_ML-1M_GTS_17","planning_KuaiRec_GTS_17"]:
        folder=root/name
        if not (folder/"verification.json").exists():continue
        frame=pd.read_parquet(folder/"metrics.parquet");summ=frame.groupby("method_id")[["recall","ndcg"]].mean().reset_index()
        summ.to_csv(out/f"tables/{name}.csv",index=False);extra_tables[name]=summ
        if name.startswith("grpo"):
            contrasts=[contrast(frame,"GRPO-R6","SFT"),contrast(frame,"GRPO-R6","REINFORCE-R6"),contrast(frame,"GRPO-R7","GRPO-R6","ndcg")]
            # Compare to the stronger static baselines on exactly the same validation users.
            users=frame.user_key.unique()
            baseline=data[(data.dataset=="ML-1M")&(data.protocol=="GTS")&(data.seed==17)&data.user_key.isin(users)]
            assert baseline.user_key.nunique()==len(users)
            combined=pd.concat([frame,baseline],ignore_index=True)
            contrasts.extend([contrast(combined,"GRPO-R6","C3.static_cos.common_root"),contrast(combined,"GRPO-R6","C3.static_dot.common_root")])
            pd.DataFrame(contrasts).to_csv(out/"tables/grpo_contrasts.csv",index=False)
        else:
            pd.DataFrame([contrast(frame,"binary","optimistic"),contrast(frame,"C3.PlanK-study","C3.plan1_cos")]).to_csv(out/"tables/planning_contrasts.csv",index=False)
    world=root/"world_KuaiRec_GTS_17"
    if (world/"verification.json").exists():
        pred=pd.read_parquet(world/"predictions.parquet");p=pred.prob.clip(1e-7,1-1e-7)
        pred["loss"]=-pred.y*np.log(p)-(1-pred.y)*np.log(1-p)
        macro=pred.groupby(["model","user"]).loss.mean().groupby("model").agg(["mean","count"]).reset_index()
        macro.columns=["model","user_macro_logloss","users"];macro.to_csv(out/"tables/world_macro.csv",index=False)
        extra_tables["world"]=macro
    # Preserve all inventory cells; distinguish data absence, missing implementation, and pilots.
    registry=pd.read_csv("research/registry.tsv",sep="\t",keep_default_na=False)
    for idx,row in registry.iterrows():
        flags=set(row.requires_flags.split("+"));dataset=row.dataset;hyp=row.hypothesis;protocol=row.protocol
        source_missing=(dataset in ["ML-1M","YAMBDA"] and "E" in flags) or (dataset=="KuaiRec" and "D" in flags)
        registry.loc[idx,["stage","verdict","reason"]]=["inventory","pending","Implementation or dependency not yet validated"]
        if source_missing:
            registry.loc[idx,["stage","verdict","reason","eligible"]]=["blocked","unavailable","No exposure denominator" if dataset in ["ML-1M","YAMBDA"] else "No explicit dislike signal","false"]
        elif hyp in pairs:
            result=comparisons[(comparisons.dataset==dataset)&(comparisons.protocol==protocol)&(comparisons.hypothesis==hyp)]
            if len(result):
                r=result.iloc[0];registry.loc[idx,["stage","verdict","reason","eligible","artifact_ref"]]=["pilot",r.verdict,f"Validation only; {int(r.seeds)} seeds, {int(r.n_users)} users"+("; no repeat-eligible cohort" if r.verdict=="structural_tie" else ""),"false" if r.verdict=="structural_tie" else "true","research/report/tables/confidence_contrasts.csv"]
        elif dataset=="ML-1M" and protocol=="GTS" and hyp in ["H08c","H10a","H10b"]:
            registry.loc[idx,["stage","verdict","reason","artifact_ref"]]=["pilot","descriptive","One-seed validation pilot; fixed short training budget","research/report/tables/grpo_contrasts.csv"]
        elif dataset=="KuaiRec" and protocol=="GTS" and hyp in ["H03a","H03b","H06a","H06b","H07"]:
            registry.loc[idx,["stage","verdict","reason","artifact_ref"]]=["pilot","descriptive","One-seed validation; H07 restricted windows, GRU/Set20 parameter counts differ","research/report/tables/world_macro.csv"]
        elif dataset=="KuaiRec" and protocol=="GTS" and hyp=="H04" and "planning_KuaiRec_GTS_17" in extra_tables:
            registry.loc[idx,["stage","verdict","reason","artifact_ref"]]=["pilot","descriptive","64 validation users, 16 particles, common response model","research/report/tables/planning_contrasts.csv"]
        elif dataset=="KuaiRec" and "J" in flags:
            registry.loc[idx,["stage","verdict","reason"]]=["blocked","incomplete","J0 ECE=0.0884 exceeds the predeclared 0.05 validation gate"]
    registry.to_csv("research/registry.tsv",sep="\t",index=False)
    registry.to_csv(out/"coverage.tsv",sep="\t",index=False)
    (out/"hypotheses").mkdir(exist_ok=True)
    for hypothesis, cells in registry.groupby("hypothesis"):
        text=f"# {hypothesis}\n\nMethod: {cells.iloc[0].method}. Control: {cells.iloc[0].control}. Evidence: {cells.iloc[0].evidence}.\n\n"
        text+="No confirmatory test verdict has been issued.\n\n"
        text+=md_table(cells[["dataset","protocol","stage","verdict","reason"]])+"\n"
        results=comparisons[comparisons.hypothesis==hypothesis]
        if len(results):text+="\nNominal validation intervals:\n\n"+md_table(results[["dataset","protocol","delta","ci_low","ci_high","n_users","seeds"]])+"\n"
        (out/"hypotheses"/f"{hypothesis}.md").write_text(text)
    main_table=summary[summary.method_id.str.endswith("static_cos.common_root")][["dataset","protocol","method_id","recall_mean","ndcg_mean"]]
    def effect(row):
        return f"{row['delta']:+.6f} [{row['ci_low']:.6f}, {row['ci_high']:.6f}]"
    def confidence_effect(dataset,hypothesis):
        return comparisons[(comparisons.dataset==dataset)&(comparisons.protocol=="GTS")&(comparisons.hypothesis==hypothesis)].iloc[0]
    grpo_effects=pd.read_csv(out/"tables/grpo_contrasts.csv").set_index("control")
    outcome_effects=pd.read_csv(out/"tables/planning_contrasts.csv").set_index("method")
    world_macro=extra_tables["world"].set_index("model").user_macro_logloss
    ml,kuai=confidence_effect("ML-1M","H01"),confidence_effect("KuaiRec","H01")
    blocks=["# MF-MDP study v1: interim validation report", "This report contains validation experiments, not confirmatory test conclusions. No T evaluation was run.",
        "## Main findings",
        f"1. On GTS validation, C1 minus C0 changes Static-cos Recall by {effect(ml)} on ML-1M ({int(ml.n_users)} users) and {effect(kuai)} on KuaiRec ({int(kuai.n_users)} users), averaged over {int(ml.seeds)} seeds. These estimates isolate the catalog background at fixed factors. See the separate C2/C1 and C4/C3 contrasts for the extra weight and intensity effects.",
        f"2. GRPO-Recall minus SFT is {effect(grpo_effects.loc['SFT'])}, and minus REINFORCE is {effect(grpo_effects.loc['REINFORCE-R6'])}. On the same {int(grpo_effects.loc['SFT','n_users'])} users, GRPO minus Static-dot is {effect(grpo_effects.loc['C3.static_dot.common_root'])}. The short training pilot does not establish an advantage over these controls.",
        f"3. Binary minus optimistic Recall is {effect(outcome_effects.loc['binary'])} on {int(outcome_effects.loc['binary','n_users'])} KuaiRec/GTS validation users. This pilot does not establish improved LIST quality. The first chosen action matches exactly, as required.",
        f"4. User-macro response LogLoss is {world_macro['X1']:.6f} for X1, {world_macro['B-GRU']:.6f} for GRU and {world_macro['Set20']:.6f} for Set20. Predictive accuracy alone does not establish a benefit from event order. The parameter counts are not fully matched.",
        "5. Further simulator claims are blocked by J0 calibration (ECE 0.0884 >0.05). The approximate VK_IP GTS cohort has only two users, and the neural third-step pilot only 19 windows; neither supports a broad conclusion.",
        "All intervals above are nominal, descriptive validation intervals. No family-corrected confirmatory claim is made.",
        "## Completed evidence",f"- {len(inventory)} verified confidence runs across five dataset labels and both protocols. Each fixed-factor run evaluates C0–C4 plus C3-bin; 30 ranking configurations share their eligible users.",
        "- 10,500 regular-condition pair replacements agree with independent dense solves (maximum absolute error below 7e-15). Ill-conditioned drift is separately reported.",
        "- Response, GRU/Set20, neural dynamics, GRPO and outcome/MCTS pilots have separate artifact verification. A positive point estimate is not a confirmed hypothesis.",
        "## Fixed-factor confidence", "![Confidence comparison](figures/confidence.png)",md_table(main_table),
        "All targets, including cold or unretrieved items, remain in Recall denominators. C3 cosine top-100 is the common pool; full-catalog C3 dot/cosine controls are in the CSV tables. C3-bin controls repeated positives. H02b repeat cohorts currently refer to known-factor positive histories.",
        "Paired user bootstrap intervals (10,000 resamples) are in `tables/confidence_contrasts.csv`. Seeds are averaged within user before resampling. These are nominal descriptive intervals; no Holm-confirmatory claims are made on validation.",
        "## Data scope", "ML-1M uses ratings >=4 and rating/5 strength. KuaiRec uses the small matrix and watch_ratio >=.8; strength is clipped at 1. YAMBDA is a deterministic 1% hash of users from official 50M listens (86 users before eligibility). VK uses explicitly approximate early-training top-1% filters inside the official up0.001_ip0.001 source slice. Official week25/week26 are respected for VK GTS.",
        "The approximate VK_IP GTS validation cohort has only 2 eligible users. Its effect estimates cannot support a population conclusion. Selection on early popular items causes severe temporal attrition. VK_UP and VK_IP are dependent slices, not independent replications.",
        "## Response and dynamics"]
    if "world" in extra_tables:blocks.append(md_table(extra_tables["world"]))
    blocks.extend(["J0 fails the ECE<=0.05 gate (0.0884). Thus H11 simulator-transfer experiments remain blocked. The third-step comparison has only 19 windows; it is an implementation pilot, not a noninferiority result. GRU and Set20 differ in parameter counts. Early stopping and temperature calibration share the internal holdout in this pilot.","## Offline GRPO"])
    blocks.append("![GRPO paired pilot effects](figures/grpo_pilot.png)")
    if "grpo_ML-1M_GTS_17" in extra_tables:blocks.append(md_table(extra_tables["grpo_ML-1M_GTS_17"]))
    blocks.extend(["GRPO starts from the same SFT weights as REINFORCE. There are 20 collections, 8 lists per root, final Recall/nDCG reward, frozen reference, exact masked KL and stored supports. SFT-extra matches extra optimizer steps, not elapsed time. Quality is measured on 128 common validation users. `tables/grpo_contrasts.csv` also compares with Static on these exact users.","## Outcomes and planning"])
    if "planning_KuaiRec_GTS_17" in extra_tables:blocks.append(md_table(extra_tables["planning_KuaiRec_GTS_17"]))
    blocks.extend(["The first action is invariant between optimistic, binary and no-update laws. All particles share one selected list prefix. PlanK-study uses optimistic C3 transitions, depth3, 128 paths, width20, zero terminal value and root_topK. It is not the legacy paper trajectory readout. Timing here excludes initial-state/retrieval work and cannot establish H12.",
        "## Remaining work", "The 230-cell registry retains all missing conditions. Not yet complete: full test freeze/evaluation; confidence tuning and shuffled-strength controls; response-model replication and parameter-matched order controls; three-class VK response and H05; calibrated independent judge and GRPO-SIM; stochastic depth interaction H09; full-request paired latency H12; float32 and cache performance K03.",
        "Next compute should first address the weakly calibrated judge, small H07 cohort and VK_IP temporal attrition. Expanding training or choosing models using these validation results requires a newly recorded configuration before test access. Preserve negative and inconclusive results.",
        "## Reproduction", "See `reproduce.md`, `tables/run_inventory.csv`, and each git-ignored run's manifest/verification files. All original paper/reproduction artifacts remain intact. The status-hash ordering defect in early GPU pilots was repaired with original manifests preserved; scientific artifact hashes were unchanged."])
    (out/"findings.md").write_text("\n\n".join(blocks)+"\n")
    (out/"README.md").write_text("# Study v1\n\n[Interim findings](findings.md) · [Coverage](coverage.tsv) · [Numerical audit](hypotheses/KERNEL.md) · [Reproduction](reproduce.md)\n\nOnly completed, independently verified validation outputs are included. No test claim is made.\n")
    write_json(out/"coverage_summary.json",{"cells":len(registry),"stages":registry.stage.value_counts().to_dict(),"verdicts":registry.verdict.value_counts().to_dict(),"verified_confidence_runs":len(inventory)})
    print(json.loads((out/"coverage_summary.json").read_text()))


if __name__=="__main__":main()
