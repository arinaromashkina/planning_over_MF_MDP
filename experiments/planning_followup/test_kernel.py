import itertools
import numpy as np
from shared import one_step
from kernel import State, advance, values, greedy, beam, mcts, path_value


def test_action_kernel_matches_direct_confidence_replacement_at_every_step():
    rng=np.random.default_rng(16)
    V=rng.normal(size=(8,4)); alpha=7.
    c=np.ones(8);c[:2]=1+alpha
    p=np.zeros(8);p[:2]=1.
    A=V.T@(c[:,None]*V)+.4*np.eye(4);b=V.T@(c*p)
    W=V[2:];P=np.linalg.inv(A);u=P@b
    state=State(W@P@W.T,W@u)
    for action in (3,1,4):
        for j in range(len(W)):
            if j in state.used: continue
            expected=np.linalg.solve(A+alpha*np.outer(W[j],W[j]),b+(1+alpha)*W[j])@W[j]
            np.testing.assert_allclose(values(state,alpha)[j],expected,atol=2e-12)
        state=advance(state,action,alpha)
        A+=alpha*np.outer(W[action],W[action]);b+=(1+alpha)*W[action]
        np.testing.assert_allclose(state.K,W@np.linalg.inv(A)@W.T,atol=2e-12)
        np.testing.assert_allclose(state.q,W@np.linalg.solve(A,b),atol=2e-12)
    q=np.array([.1,.4]);l=np.array([.2,.3])
    np.testing.assert_allclose(one_step(q,l,alpha,1+alpha),(q+(1+alpha)*l)/(1+alpha*l))


def test_search_matches_exhaustive_objective_and_has_valid_rollouts():
    rng=np.random.default_rng(33);W=rng.normal(size=(5,3))
    state=State(W@W.T*.1,W@rng.normal(size=3))
    alpha=2.
    paths=list(itertools.permutations(range(5),3))
    expected=sorted(paths,key=lambda p:(-path_value(state,p,alpha,.9),p))[0]
    found,diag=beam(state,alpha,100,5,3,.9)
    assert tuple(found)==expected
    np.testing.assert_allclose(diag['objective'],path_value(state,expected,alpha,.9))
    first,diagnostic=mcts(state,alpha,simulations=1,width=5,horizon=3,gamma=.9)
    assert first==greedy(state,alpha,3,5,.9)[0]
    np.testing.assert_allclose(diagnostic['objective'],path_value(state,first,alpha,.9))
    path,diagnostic=mcts(state,alpha,simulations=256,width=5,horizon=3)
    assert len(set(path))==len(path)==3
    assert diagnostic['root_visits']==256
    assert diagnostic['searched_length']+diagnostic['tail_length']==3
    assert mcts(state,alpha,simulations=20,width=5,horizon=1)[0]==greedy(state,alpha,1,5)[0]
