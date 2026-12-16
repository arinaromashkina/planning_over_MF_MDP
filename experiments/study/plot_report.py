"""Publication-ready plots from exported aggregates; no raw events required."""
from __future__ import annotations
import csv
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def read(path):
    with path.open() as stream:return list(csv.DictReader(stream))


def main():
    root=Path("research/report");out=root/"figures";out.mkdir(exist_ok=True)
    summaries=read(root/"tables/confidence_summary.csv")
    contrasts=read(root/"tables/confidence_contrasts.csv")
    datasets=["ML-1M","KuaiRec","YAMBDA","VK_IP","VK_UP"]
    schemes=["C0","C1","C2","C3","C4"]
    fig,axes=plt.subplots(1,2,figsize=(10,4.2),layout="constrained")
    for ax,protocol in zip(axes,["LLN","GTS"]):
        values=[];labels=[]
        for dataset in datasets:
            rows={r["method_id"].split(".")[0]:float(r["recall_mean"]) for r in summaries
                  if r["dataset"]==dataset and r["protocol"]==protocol and r["method_id"].endswith("static_cos.common_root")}
            n=next(int(r["n_users"]) for r in contrasts if r["dataset"]==dataset and r["protocol"]==protocol and r["hypothesis"]=="H01")
            values.append([100*(rows[s]-rows["C3"]) if n>=30 else np.nan for s in schemes])
            suffix=' approx' if dataset.startswith('VK') else ' 1% pilot' if dataset=='YAMBDA' else ' small' if dataset=='KuaiRec' else ''
            labels.append(f"{dataset}{suffix}\n(n={n})")
        values=np.array(values);cmap=plt.colormaps["RdBu"].copy();cmap.set_bad("#e8e8e8")
        im=ax.imshow(values,cmap=cmap,vmin=-3,vmax=3,aspect="auto")
        for i in range(len(datasets)):
            for j in range(len(schemes)):
                ax.text(j,i,"n too small" if not np.isfinite(values[i,j]) else f"{values[i,j]:+.2f}",
                        ha="center",va="center",fontsize=8,color="white" if np.isfinite(values[i,j]) and abs(values[i,j])>2 else "black")
        ax.set_xticks(range(len(schemes)),schemes);ax.set_yticks(range(len(datasets)),labels,fontsize=8)
        ax.set_title(protocol+" validation · 3 seeds");ax.tick_params(length=0)
    fig.colorbar(im,ax=axes,shrink=.8,label="Recall@10 difference from C3 (percentage points)")
    fig.suptitle("Five confidence schemes at fixed factors and a common C3 cosine pool",fontsize=11)
    for suffix in ["pdf","png"]:fig.savefig(out/f"confidence.{suffix}",dpi=180)
    plt.close(fig)
    rows=read(root/"tables/grpo_contrasts.csv")
    rows=[r for r in rows if r["method"]=="GRPO-R6" and r["metric"]=="recall"]
    fig,ax=plt.subplots(figsize=(7.4,3.8),layout="constrained")
    for j,r in enumerate(rows):
        mean,low,high=[100*float(r[k]) for k in ["delta","ci_low","ci_high"]]
        ax.errorbar(mean,j,xerr=[[mean-low],[high-mean]],fmt="o",color="#126b88",capsize=4)
    ax.axvline(0,color="#777",linewidth=1,linestyle="--")
    labels=["SFT","REINFORCE","Static cosine","Static dot"]
    ax.set_yticks(range(len(rows)),labels);ax.invert_yaxis()
    ax.set_xlabel("GRPO-Recall minus control, Recall@10 percentage points")
    ax.set_title("ML-1M/GTS validation pilot · 128 paired users · one seed\nNominal 95% user-bootstrap intervals; 20 collections",fontsize=11)
    ax.spines[["top","right"]].set_visible(False)
    for suffix in ["pdf","png"]:fig.savefig(out/f"grpo_pilot.{suffix}",dpi=180)
    plt.close(fig)


if __name__=="__main__":main()
