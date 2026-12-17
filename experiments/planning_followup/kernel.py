"""Exact restricted-catalog MF-MDP in action coordinates; matched post-dot reward."""
from dataclasses import dataclass, field
import numpy as np


@dataclass
class State:
    K: np.ndarray
    q: np.ndarray
    used: tuple = ()


def values(state, alpha):
    leverage = np.diag(state.K)
    return state.q + leverage*(1+alpha-alpha*state.q)/(1+alpha*leverage)


def advance(state, action, alpha):
    assert action not in state.used
    z = state.K[:, action]
    denominator = 1+alpha*z[action]
    assert denominator > 0
    return State(state.K-alpha*np.outer(z,z)/denominator,
                 state.q+z*(1+alpha-alpha*state.q[action])/denominator,
                 (*state.used, int(action)))


def candidates(state, alpha, width):
    score = values(state, alpha)
    allowed = np.ones(len(score), dtype=bool)
    allowed[list(state.used)] = False
    ids = np.flatnonzero(allowed)
    return ids[np.lexsort((ids, -score[ids]))[:width]], score


def greedy(root, alpha, horizon=10, width=100, gamma=.95):
    state, path, total = root, [], 0.
    for depth in range(horizon):
        ids, score = candidates(state, alpha, width)
        if not len(ids): break
        item = int(ids[0])
        path.append(item)
        total += gamma**depth * float(score[item])
        state = advance(state, item, alpha)
    return path, total


def path_value(root, path, alpha, gamma=.95):
    state, total = root, 0.
    for depth, item in enumerate(path):
        total += gamma**depth * float(values(state, alpha)[item])
        state = advance(state, item, alpha)
    return total


def beam(root, alpha, beam_width=8, width=10, horizon=10, gamma=.95):
    current = [(0., (), root)]
    for depth in range(horizon):
        proposed = []
        for total, path, state in current:
            ids, score = candidates(state, alpha, width)
            proposed.extend((total+gamma**depth*float(score[i]), (*path,int(i)), state,int(i)) for i in ids)
        if not proposed: break
        proposed.sort(key=lambda r:(-r[0],r[1]))
        current = [(total,path,advance(state,item,alpha)) for total,path,state,item in proposed[:beam_width]]
    return list(current[0][1]), {'objective': current[0][0], 'searched_length': len(current[0][1]), 'tail_length': 0}


@dataclass
class Node:
    state: State
    depth: int
    visits: int = 0
    ids: np.ndarray | None = None
    rewards: np.ndarray | None = None
    counts: np.ndarray | None = None
    q: np.ndarray | None = None
    children: dict = field(default_factory=dict)


def mcts(root_state, alpha, simulations=256, width=3, c_uct=.05, horizon=10, gamma=.95):
    root = Node(root_state,0)
    ids,_ = candidates(root_state,alpha,width)
    scale = max(1.,float(np.max(np.abs(values(root_state,alpha)[ids])))) if len(ids) else 1.
    def expand(node):
        if node.ids is not None: return
        node.ids, score = candidates(node.state,alpha,width)
        node.rewards = score[node.ids]/scale
        node.counts = np.zeros(len(node.ids),dtype=np.int64)
        node.q = np.zeros(len(node.ids))
    max_depth = 0
    for _ in range(simulations):
        node, path = root, []
        while node.depth<horizon:
            expand(node)
            if not len(node.ids): break
            unvisited = np.flatnonzero(node.counts==0)
            j = int(unvisited[0]) if len(unvisited) else int(np.argmax(node.q+c_uct*np.sqrt(
                np.log(max(1,node.visits))/(node.counts+1))))
            path.append((node,j))
            fresh = j not in node.children
            if fresh: node.children[j] = Node(advance(node.state,int(node.ids[j]),alpha),node.depth+1)
            node = node.children[j]
            if fresh: break
        max_depth = max(max_depth,node.depth)
        _,G = greedy(node.state,alpha,horizon-node.depth,width,gamma)
        G /= scale
        node.visits += 1
        for parent,j in reversed(path):
            G = parent.rewards[j]+gamma*G
            parent.counts[j] += 1
            parent.q[j] += (G-parent.q[j])/parent.counts[j]
            parent.visits += 1
    node,path = root,[]
    while node.children and len(path)<horizon:
        j=max(node.children,key=lambda j:(node.q[j],node.counts[j],-int(node.ids[j])))
        path.append(int(node.ids[j]))
        node=node.children[j]
    length=len(path)
    tail,_=greedy(node.state,alpha,horizon-length,width,gamma)
    path.extend(tail)
    return path,{'searched_length':length,'tail_length':len(tail),'max_depth':max_depth,
                 'root_visits':root.visits,'objective':path_value(root_state,path,alpha,gamma)}
