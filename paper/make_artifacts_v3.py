"""Render portable v3 figures from bundled, provenance-labeled summaries."""
from pathlib import Path
import csv
import json
import os
os.environ.setdefault('MPLCONFIGDIR', '/tmp/mfmdp-paper-matplotlib')
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

P = Path(__file__).resolve().parent
plt.rcParams.update({'font.size': 9, 'axes.titlesize': 10, 'axes.labelsize': 9,
                     'legend.fontsize': 8, 'font.family': 'DejaVu Sans', 'pdf.fonttype': 42})
blue, orange = '#2266A4', '#C86422'
rows = json.loads((P/'evidence/cluster_verified.json').read_text())
fig, axes = plt.subplots(1,2,figsize=(7.1,2.8),gridspec_kw={'width_ratios':[1.1,1]})
for prot,color,shift in [('lln',blue,-.07),('gts',orange,.07)]:
 data=[r for r in rows if r['protocol']==prot]
 x=np.arange(3)+shift
 means=np.array([r['contrasts'][f"cluster_static|K{r['K']}"]['mean'] for r in data])
 cis=np.array([r['contrasts'][f"cluster_static|K{r['K']}"]['ci95'] for r in data])
 axes[0].errorbar(x,means,yerr=[means-cis[:,0],cis[:,1]-means],fmt='o',capsize=3,color=color,label=prot.upper())
axes[0].axhline(0,color='.45',lw=.8,ls='--')
axes[0].set_xticks(range(3),['30','50','100'])
axes[0].set_xlabel('Number of clusters K')
axes[0].set_ylabel('MCTS minus cluster-static')
axes[0].set_title('A. Improvement within cluster policies')
axes[0].legend(loc='upper right')
for prot,color,shift in [('lln',blue,-.17),('gts',orange,.17)]:
 row=next(r for r in rows if r['protocol']==prot and r['K']==50)
 names=['cluster_static|K50','cluster_plank100|K50','pop_cluster|K50','item_greedy|K0']
 axes[1].bar(np.arange(4)+shift,[row['means'][a] for a in names],width=.33,color=color,label=prot.upper())
axes[1].set_xticks(range(4),['Cluster\nstatic','Cluster\nMCTS','Cluster\npopularity','Item\nstatic'])
axes[1].set_ylim(0,.62)
axes[1].set_ylabel('Mean replay reward')
axes[1].set_title('B. Strong baselines on matched users')
for ax in axes: ax.spines[['right','top']].set_visible(False)
fig.tight_layout(w_pad=1.5)
for ext in ['pdf','png']: fig.savefig(P/f'cluster_v3.{ext}',bbox_inches='tight',dpi=180)
plt.close(fig)

sweep=json.loads((P/'evidence/leverage_verified.json').read_text())
fig,ax=plt.subplots(figsize=(7.1,2.45))
for reg,color,fac,label in [('stationary',blue,.95,'Zero assimilation'),('drift_strong',orange,1.05,'Strong assimilation')]:
 data=sorted([r for r in sweep if r['regime']==reg],key=lambda r:r['d_over_N'])
 x=np.array([r['d_over_N'] for r in data])*fac
 mean=np.array([r['mean'] for r in data]);cis=np.array([r['ci95_seed_bootstrap'] for r in data])
 ax.errorbar(x,mean,yerr=[mean-cis[:,0],cis[:,1]-mean],fmt='o-',color=color,capsize=3,label=label)
ax.axhline(0,color='.45',lw=.8,ls='--');ax.set_xscale('log')
ax.set_xlabel('Dimension / catalog size (d / N), logarithmic scale')
ax.set_ylabel('MCTS minus greedy: return difference')
ax.spines[['right','top']].set_visible(False);ax.legend(loc='upper left',ncol=2)
fig.tight_layout()
for ext in ['pdf','png']: fig.savefig(P/f'leverage_v3.{ext}',bbox_inches='tight',dpi=180)
plt.close(fig)

with (P/'cluster_contrasts.csv').open('w',newline='') as f:
 w=csv.writer(f);w.writerow(['protocol','K','n_users','n_seed_user_pairs','reference','difference','ci95_low','ci95_high'])
 for r in rows:
  for ref,c in r['contrasts'].items():w.writerow([r['protocol'],r['K'],r['n_users'],r['n_seed_user_pairs'],ref,c['mean'],*c['ci95']])
lines=[r'\begin{tabular}{@{}lrrll@{}}',r'\toprule',
       r'Regime & $N$ & Difference & Seed bootstrap 95\% & Student-$t$ 95\%\\',r'\midrule']
for reg,label in [('stationary','Zero assimilation'),('drift_strong','Strong assimilation')]:
 for r in sorted((r for r in sweep if r['regime']==reg),key=lambda r:r['N']):
  b=r['ci95_seed_bootstrap'];t=r['ci95_seed_t']
  lines.append(f"{label} & {r['N']:,} & ${r['mean']:+.4f}$ & $[{b[0]:+.4f},{b[1]:+.4f}]$ & $[{t[0]:+.4f},{t[1]:+.4f}]$ "+r'\\')
lines.extend([r'\bottomrule',r'\end{tabular}'])
(P/'leverage_table.tex').write_text('\n'.join(lines)+'\n')
print('Rendered cluster_v3, leverage_v3; wrote 24 matched cluster contrasts and the scale table.')
