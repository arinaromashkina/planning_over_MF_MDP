"""Exact fixed-pool cosine planning, including user norm under rank-one updates."""
from dataclasses import dataclass, field
import numpy as np


@dataclass(frozen=True)
class State:
    K: np.ndarray
    B: np.ndarray
    t: np.ndarray
    q: np.ndarray
    u2: float
    norms: np.ndarray
    used: tuple = ()


def root_state(W,P,u):
    Z=W@P
    return State(Z@W.T,Z@Z.T,Z@u,W@u,float(u@u),np.linalg.norm(W,axis=1))


def values(state,delta,kappa,eta=.1,timing="post"):
    leverage=np.diag(state.K)
    w=(kappa-delta*state.q)/(1+delta*leverage)
    shift=leverage*w
    if timing=="post":
        u2=state.u2+2*w*state.t+w*w*np.diag(state.B)
        assert u2.min(initial=0.) > -1e-7
        relevance=(state.q+shift)/np.maximum(state.norms*np.sqrt(np.maximum(u2,0)),1e-30)
    else:
        relevance=state.q/np.maximum(state.norms*np.sqrt(max(0.,state.u2)),1e-30)
    return np.clip(relevance,-1,1)+eta/(1+np.abs(shift))


def advance(state,action,delta,kappa):
    assert action not in state.used
    col=state.K[:,action];bcol=state.B[:,action]
    denominator=1+delta*col[action];assert denominator>0
    h=delta/denominator;w=(kappa-delta*state.q[action])/denominator
    outer=np.outer(col,col)
    K=state.K-h*outer if delta else state.K
    B=state.B-h*(np.outer(col,bcol)+np.outer(bcol,col))+h*h*bcol[action]*outer if delta else state.B
    t=state.t+w*bcol-h*col*(state.t[action]+w*bcol[action])
    u2=state.u2+2*w*state.t[action]+w*w*bcol[action]
    assert u2 > -1e-7
    return State(K,B,t,state.q+w*col,max(0.,float(u2)),state.norms,(*state.used,int(action)))


def candidates(state,delta,kappa,width,eta=.1,timing="post"):
    reward=values(state,delta,kappa,eta,timing)
    allowed=np.ones(len(reward),dtype=bool);allowed[list(state.used)]=False
    ids=np.flatnonzero(allowed)
    return ids[np.lexsort((ids,-reward[ids]))[:width]],reward


def greedy(root,delta,kappa,horizon=10,gamma=.95,eta=.1,timing="post"):
    state=root;path=[];total=0.
    for depth in range(horizon):
        ids,reward=candidates(state,delta,kappa,1,eta,timing)
        if not len(ids):break
        item=int(ids[0]);path.append(item);total+=gamma**depth*float(reward[item])
        state=advance(state,item,delta,kappa)
    return path,dict(objective=total,searched_length=0,tail_length=len(path))


@dataclass
class Node:
    state: State
    depth: int
    visits: int = 0
    ids: np.ndarray | None = None
    rewards: np.ndarray | None = None
    prior: np.ndarray | None = None
    counts: np.ndarray | None = None
    q: np.ndarray | None = None
    children: dict = field(default_factory=dict)


def mcts(root_state,delta,kappa,simulations=256,width=5,c_uct=.1,horizon=10,gamma=.95,eta=.1,timing="post"):
    root=Node(root_state,0);max_depth=0
    def expand(node):
        if node.ids is not None:return
        node.ids,r=candidates(node.state,delta,kappa,width,eta,timing)
        node.rewards=(r[node.ids]+1)/(2+eta)
        node.prior=2+np.clip(node.state.q[node.ids]/np.maximum(
            node.state.norms[node.ids]*np.sqrt(max(0.,node.state.u2)),1e-30),-1,1)
        node.counts=np.zeros(len(node.ids),dtype=np.int64);node.q=np.zeros(len(node.ids))
    def leaf(node):
        if node.depth>=horizon:return 0.
        expand(node)
        if not len(node.ids):return 0.
        remaining=min(horizon-node.depth,len(node.state.q)-len(node.state.used))
        return float(max(node.rewards))*sum(gamma**k for k in range(remaining))
    for _ in range(simulations):
        node=root;path=[]
        while node.depth<horizon:
            expand(node)
            if not len(node.ids):break
            unvisited=np.flatnonzero(node.counts==0)
            j=int(unvisited[0]) if len(unvisited) else int(np.argmax(
                node.q+c_uct*np.sqrt(np.log(max(1,node.visits))*node.prior/(node.counts+1))))
            path.append((node,j));fresh=j not in node.children
            if fresh:node.children[j]=Node(advance(node.state,int(node.ids[j]),delta,kappa),node.depth+1)
            node=node.children[j]
            if fresh:break
        max_depth=max(max_depth,node.depth);G=leaf(node);node.visits+=1
        for parent,j in reversed(path):
            G=parent.rewards[j]+gamma*G;parent.counts[j]+=1
            parent.q[j]+=(G-parent.q[j])/parent.counts[j];parent.visits+=1
    node=root;path=[]
    while node.children and len(path)<horizon:
        j=max(node.children,key=lambda j:(node.q[j],node.counts[j],-int(node.ids[j])))
        path.append(int(node.ids[j]));node=node.children[j]
    searched=len(path)
    tail,_=greedy(node.state,delta,kappa,horizon-searched,gamma,eta,timing);path+=tail
    state=root_state;total=0.
    for depth,item in enumerate(path):
        total+=gamma**depth*float(values(state,delta,kappa,eta,timing)[item])
        state=advance(state,item,delta,kappa)
    return path,dict(objective=total,searched_length=searched,tail_length=len(tail),max_depth=max_depth)
