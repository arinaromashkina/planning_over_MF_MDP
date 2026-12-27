"""Frozen factors/data and transparent confidence-specific state constructors."""
from dataclasses import dataclass
import json
from pathlib import Path
import sys
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
for directory in ("archive_comparison", "planning_gain"):
    sys.path.insert(0, str(ROOT/"experiments"/directory))
from common import sha, write_json, finish_manifest
from mf_mdp.study.metrics import stable_rank

CONDITIONS = tuple(d+"_"+p for d in ("ML-1M","KuaiRec","YAMBDA","VK_UP","VK_IP") for p in ("LLN","GTS"))
VARIANTS = ("A0","C0","C1","C2","C3-bin","C3","C4","paper_unit")
PRIOR = Path("/root/work/mf-mdp-planning-gain/outputs")
REMAINING = Path("/root/work/mf-mdp-remaining-benchmarks/outputs")


def sources():
    paths = [ROOT/"experiments/als_vs_ials"/name for name in
             ("shared.py","kernel.py","run.py","prepare_strengths.py")]
    paths += [ROOT/"experiments/archive_comparison"/name for name in ("common.py","matched.py")]
    paths += [ROOT/"src/mf_mdp/study/metrics.py",ROOT/"experiments/planning_gain/train.py"]
    return {str(p.relative_to(ROOT)):sha(p) for p in paths if p.exists()}


def prepared(condition):
    from train import data_path
    return data_path(*condition.rsplit("_",1))


def selection(condition):
    if condition.startswith(("ML-1M_","KuaiRec_")):
        p = PRIOR/"planning_20261217"/(condition+"_selection")/"selection.json"
        return json.loads(p.read_text())["mf"]
    return json.loads((REMAINING/"training"/(condition+"_selection.json")).read_text())["selected"]


def factor_path(condition, seed):
    if seed == 0:
        return Path(selection(condition)["path"])/"best_factors.npy"
    base = PRIOR/"planning_20261217" if condition.startswith(("ML-1M_","KuaiRec_")) else REMAINING/"training"
    return base/f"{condition}_fit_seed{seed}"/"best_factors.npy"


def cohort(data, stage):
    if stage == "valid":
        from train import users_for
        return users_for(data,stage,1000)
    available = data.arrays["test_users"]
    return np.sort(np.random.default_rng(20261219).choice(available,min(2000,len(available)),replace=False))


def search_cohort(users):
    return set(np.random.default_rng(20261227).choice(users,min(500,len(users)),replace=False).tolist())


@dataclass(frozen=True)
class State:
    P: np.ndarray
    u: np.ndarray


def initialize(V, history, strengths, variant, alpha, lam, gram):
    ids, inverse, counts = np.unique(history,return_inverse=True,return_counts=True)
    background = 0. if variant in ("A0","C0") else 1.
    if variant == "A0": confidence = counts.astype(float)
    elif variant in ("C0","C1"): confidence = np.ones(len(ids))
    elif variant == "C2": confidence = np.full(len(ids),2.)
    elif variant == "C3-bin": confidence = np.full(len(ids),1+alpha)
    elif variant == "C4": confidence = 1+alpha*np.bincount(inverse,weights=strengths,minlength=len(ids))
    else: confidence = 1+alpha*counts
    W = V[ids]
    A = background*gram + lam*np.eye(V.shape[1]) + (W.T*(confidence-background))@W
    b = W.T@confidence
    return State(np.linalg.solve(A,np.eye(V.shape[1])),np.linalg.solve(A,b))


def increments(variant, alpha):
    if variant in ("A0","C0","paper_unit"): return 1.,1.
    if variant == "C1": return 0.,1.
    if variant == "C2": return 1.,2.
    return float(alpha),float(1+alpha)


def scores(V, ids, state, delta, kappa):
    W=V[ids];Z=W@state.P;q=W@state.u
    norms=np.linalg.norm(W,axis=1);u2=float(state.u@state.u)
    leverage=np.einsum("ij,ij->i",W,Z)
    step=(kappa-delta*q)/(1+delta*leverage)
    shift=leverage*step
    post_norm2=u2+2*step*(Z@state.u)+step**2*np.einsum("ij,ij->i",Z,Z)
    assert post_norm2.min(initial=0.) > -1e-8
    return dict(dot=q,cos=q/np.maximum(norms*np.sqrt(max(0.,u2)),1e-30),
                post_dot=q+shift,
                post_cos=(q+shift)/np.maximum(norms*np.sqrt(np.maximum(post_norm2,0.)),1e-30),
                shift=shift,leverage=leverage)
