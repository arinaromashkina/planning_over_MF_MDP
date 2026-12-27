"""Independent full-catalog normal equations and sequential cosine parity."""
import numpy as np
from shared import initialize,increments,scores,VARIANTS
from kernel import root_state,advance,values,greedy,mcts


def test_all_states_and_sequential_transitions_against_dense_catalog():
    rng=np.random.default_rng(42);V=rng.normal(size=(31,6));history=np.array([0,2,2,7])
    strength=np.array([.8,1.1,1.3,.9]);alpha=4.;lam=.7
    counts=np.bincount(history,minlength=len(V));weighted=np.bincount(history,weights=strength,minlength=len(V))
    for variant in VARIANTS:
        p=(counts>0).astype(float)
        c={"A0":counts,"C0":p,"C1":np.ones(len(V)),"C2":1+p,"C3-bin":1+alpha*p,
           "C3":1+alpha*counts,"C4":1+alpha*weighted,"paper_unit":1+alpha*counts}[variant].astype(float)
        A=lam*np.eye(6)+V.T@(c[:,None]*V);b=V.T@(c*p)
        state=initialize(V,history,strength,variant,alpha,lam,V.T@V)
        np.testing.assert_allclose(state.P,np.linalg.inv(A),atol=1e-12)
        np.testing.assert_allclose(state.u,np.linalg.solve(A,b),atol=1e-12)
        pool=np.array([1,3,5,8,11,15,20]);kernel=root_state(V[pool],state.P,state.u)
        delta,kappa=increments(variant,alpha)
        actual=scores(V,pool,state,delta,kappa)
        for local,item in enumerate(pool):
            v=V[item];uplus=np.linalg.solve(A+delta*np.outer(v,v),b+kappa*v)
            expected=uplus@v/(np.linalg.norm(uplus)*np.linalg.norm(v))
            np.testing.assert_allclose(actual["post_cos"][local],expected,atol=1e-12)
        for action in (0,3,2):
            item=pool[action];v=V[item]
            direct_before=np.linalg.solve(A,b)
            A+=delta*np.outer(v,v);b+=kappa*v
            P=np.linalg.inv(A);u=np.linalg.solve(A,b)
            reward=u@v/(np.linalg.norm(u)*np.linalg.norm(v))+.1/(1+abs(v@(u-direct_before)))
            np.testing.assert_allclose(values(kernel,delta,kappa)[action],reward,atol=1e-12)
            kernel=advance(kernel,action,delta,kappa)
            np.testing.assert_allclose(kernel.K,V[pool]@P@V[pool].T,atol=1e-12)
            np.testing.assert_allclose(kernel.B,V[pool]@P@P@V[pool].T,atol=1e-12)
            np.testing.assert_allclose(kernel.t,V[pool]@P@u,atol=1e-12)
            np.testing.assert_allclose(kernel.q,V[pool]@u,atol=1e-12)
            np.testing.assert_allclose(kernel.u2,u@u,atol=1e-12)


def test_identities_and_single_step_search():
    rng=np.random.default_rng(17);V=rng.normal(size=(12,3));h=np.array([0,1,1,3])
    gram=V.T@V
    a=initialize(V,h,np.ones(len(h)),"C3",4.,.5,gram)
    b=initialize(V,h,np.ones(len(h)),"C4",4.,.5,gram)
    np.testing.assert_array_equal(a.P,b.P);np.testing.assert_array_equal(a.u,b.u)
    a=initialize(V,h,np.ones(len(h)),"C2",1.,.5,gram)
    b=initialize(V,h,np.ones(len(h)),"C3-bin",1.,.5,gram)
    np.testing.assert_array_equal(a.P,b.P);np.testing.assert_array_equal(a.u,b.u)
    pool=np.array([2,4,5,6,7,8,9,10,11]);root=root_state(V[pool],a.P,a.u)
    expected=int(np.argmax(values(root,1.,2.)))
    assert greedy(root,1.,2.,horizon=1)[0]==[expected]
    assert mcts(root,1.,2.,horizon=1,width=len(pool),simulations=1000)[0]==[expected]


def test_pre_reward_and_width_one_tree_discounted_replay():
    rng=np.random.default_rng(20261227)
    V=rng.normal(size=(11,4));history=np.array([0,2,2])
    for variant in VARIANTS:
        state=initialize(V,history,np.ones(len(history)),variant,3.,.9,V.T@V)
        pool=np.array([1,3,4,5,6,7,8,9,10])
        delta,kappa=increments(variant,3.)
        for timing in ("pre","post"):
            root=root_state(V[pool],state.P,state.u)
            path,diag=mcts(root,delta,kappa,simulations=20,width=1,horizon=4,timing=timing)
            assert path==greedy(root,delta,kappa,horizon=4,timing=timing)[0]
            A=np.linalg.inv(state.P);b=A@state.u;total=0.
            for step,action in enumerate(path):
                v=V[pool[action]];before=np.linalg.solve(A,b)
                A=A+delta*np.outer(v,v);b=b+kappa*v
                after=np.linalg.solve(A,b)
                u=before if timing=="pre" else after
                reward=u@v/(np.linalg.norm(u)*np.linalg.norm(v))+.1/(1+abs(v@(after-before)))
                total+=.95**step*reward
            np.testing.assert_allclose(diag["objective"],total,atol=1e-12)
            assert diag["searched_length"]==4 and diag["tail_length"]==0
