import numpy as np
import pytest
from mf_mdp.study.ials import FactorSpace, Confidence
from mf_mdp.study.planning import OutcomeState, outcome_step, optimistic_mcts
from mf_mdp.study.metrics import stable_rank


def test_outcome_skip_mask_and_one_step_expectation():
    space=FactorSpace(np.array([[1.,0.],[1.,1.],[0.,1.]]),1.)
    s=OutcomeState(space.from_history(np.array([0]),Confidence()))
    accept=outcome_step(space,s,1,"accept");skip=outcome_step(space,s,1,"pass")
    assert skip.mf is s.mf and 1 in skip.shown and 1 not in s.shown
    with pytest.raises(ValueError):outcome_step(space,skip,1,"accept")
    z=s.mf.P@space.V[1];l=float(space.V[1]@z);m=float(s.mf.u@space.V[1]);w=(5-4*m)/(1+4*l)
    for q in [0.,.1,.5,.9,1.]:
        np.testing.assert_allclose(q*accept.mf.u+(1-q)*skip.mf.u,s.mf.u+q*w*z)
        np.testing.assert_allclose(q*accept.mf.P+(1-q)*skip.mf.P,s.mf.P-q*4*np.outer(z,z)/(1+4*l))


def test_mcts_depth_one_and_zero_discount_match_root_reward():
    space=FactorSpace(np.random.default_rng(17).normal(size=(12,4)),.1)
    cfg=Confidence();s=space.from_history(np.array([0]),cfg);pool=np.arange(1,12)
    values=space.score_many(s,pool,cfg);scores=values["cos"]+.1/(1+abs(values["self_shift"]))
    expected=stable_rank(pool,scores,5)
    for depth,gamma in [(1,.95),(3,0.)]:
        result,counters=optimistic_mcts(space,s,pool,cfg,k=5,depth=depth,gamma=gamma,paths=64,width=11)
        assert result==expected
        assert sum(counters["root_visits"].values())==64
        assert min(counters["root_visits"].values())>=1
    assert optimistic_mcts(space,s,np.array([],int))[0]==[]
