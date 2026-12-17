"""Validate scored actions against independent dense solves with a restricted pool."""
import numpy as np
from shared import paper_state,rankings,stable_rank


def test_catalog_scores_and_pool_controls_match_direct_solves():
    rng=np.random.default_rng(2026);V=rng.normal(size=(130,5));alpha=5.;reg=.4
    history=np.array([0,2,2,4,110]);pool=np.arange(100);popularity=np.arange(130,dtype=float)
    c=np.ones(130);p=np.zeros(130)
    ids,counts=np.unique(history,return_counts=True);c[ids]=1+alpha*counts;p[ids]=1
    A=V.T@(c[:,None]*V)+reg*np.eye(5);b=V.T@(c*p)
    state=paper_state(V,history,alpha,reg,V.T@V)
    np.testing.assert_allclose(state.P,np.linalg.inv(A),atol=1e-12)
    actual,ids,selected=rankings(V,pool,state,popularity,alpha)
    matched=[];unit=[]
    for i in ids:
        v=V[i]
        matched.append(np.linalg.solve(A+alpha*np.outer(v,v),b+(1+alpha)*v)@v)
        unit.append(np.linalg.solve(A+np.outer(v,v),b+v)@v)
    assert actual['plan1_matched']==stable_rank(ids,np.array(matched),10)
    assert actual['plan1_unit']==stable_rank(ids,np.array(unit),10)
    assert actual['pool_norm']==stable_rank(selected,np.linalg.norm(V[selected],axis=1),10)
    assert actual['pool_popularity']==stable_rank(selected,popularity[selected],10)
    assert not set(selected)&set(history)
