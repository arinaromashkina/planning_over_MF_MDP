import numpy as np
import pytest
torch = pytest.importorskip("torch")
from mf_mdp.study.world import NeuralWorld, Hybrid
from mf_mdp.study.policy import ListPolicy, masked_log_probs, exact_kl, group_advantages, clipped_surrogate, rollout


def test_grpo_golden_and_masked_kl_gradients():
    advantage=group_advantages(torch.tensor([[1.,2/3,1/3,0.],[2.,2.,2.,2.]]))
    torch.testing.assert_close(advantage[0],torch.tensor([3.,1.,-1.,-3.])/np.sqrt(5))
    assert torch.all(advantage[1]==0)
    logits=torch.tensor([[1.,2.,0.]],requires_grad=True);mask=torch.tensor([[True,False,True]])
    lp=masked_log_probs(logits,mask);ref=masked_log_probs(torch.tensor([[2.,7.,1.]]),mask)
    kl=exact_kl(lp,ref,mask);kl.sum().backward()
    assert torch.all(torch.isfinite(logits.grad))
    assert float(kl)==pytest.approx(0.,abs=1e-7)
    assert clipped_surrogate(torch.tensor([np.log(1.5)]),torch.zeros(1),torch.ones(1)).item()==pytest.approx(1.2)
    assert clipped_surrogate(torch.tensor([np.log(.5)]),torch.zeros(1),-torch.ones(1)).item()==pytest.approx(-.8)


def test_rollout_replays_same_support_and_has_no_repeats():
    torch.manual_seed(17);model=ListPolicy(5,3);x=torch.randn(2,5,5);v=torch.randn(2,5,3)
    mask=torch.tensor([[True]*5,[True,False,False,False,False]])
    trajectory=rollout(model,x,v,mask,k=7)
    for row in range(2):
        actions=trajectory["actions"][row][trajectory["active"][row]].tolist()
        assert len(actions)==len(set(actions))==int(mask[row].sum())
    for t in range(7):
        lp=masked_log_probs(model(x,trajectory["prefix_means"][:,t],t,7),trajectory["masks"][:,t])
        chosen=lp.gather(1,trajectory["actions"][:,t,None]).squeeze(1)
        torch.testing.assert_close(chosen,trajectory["old_logp"][:,t])


def test_neural_prediction_precedes_outcome_and_set_is_order_invariant():
    torch.manual_seed(17);model=NeuralWorld(3).eval()
    root=torch.randn(2,9);items=torch.randn(2,3,3);y=torch.zeros(2,3)
    before=model(root,items,y);y[:,0]=1;after=model(root,items,y)
    torch.testing.assert_close(before[:,0],after[:,0])
    set_model=Hybrid(4,3,"set").eval();x=torch.randn(2,4);h=torch.randn(2,5,4);lengths=torch.tensor([5,5])
    torch.testing.assert_close(set_model(x,h,lengths),set_model(x,h.flip(1),lengths),atol=1e-6,rtol=1e-6)
    gru=Hybrid(4,3,"gru").eval()
    result=gru(x,h,lengths)
    padded=torch.cat([h,torch.randn(2,2,4)],1)
    torch.testing.assert_close(result,gru(x,padded,lengths))


def test_matched_set_has_similar_parameter_count_and_ignores_padding():
    gru = Hybrid(196, 64, "gru")
    pool = Hybrid(196, 64, "set", set_width=193).eval()
    size = lambda model: sum(p.numel() for p in model.parameters())
    assert abs(size(pool)/size(gru)-1) < .01
    x = torch.randn(2,196); h = torch.randn(2,20,65); lengths = torch.tensor([3,0])
    changed = h.clone(); changed[0,3:] = 999.; changed[1] = -999.
    torch.testing.assert_close(pool(x,h,lengths),pool(x,changed,lengths))


def test_v2_features_do_not_see_tied_or_future_outcomes(monkeypatch):
    pytest.importorskip("pandas")
    from pathlib import Path
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]/"experiments/study"))
    from run_world_v2 import prepare
    from mf_mdp.study.data import Events, Split, training_role
    from mf_mdp.study.ials import FactorSpace
    user = next(u for u in range(100) if training_role("KuaiRec",u)=="world")
    e = Events(np.full(7,user),np.array([0,99,1,2,3,4,5]),np.array([1,2,2,2,3,4,5]),
               np.array([1,1,0,0,1,1,0],bool),np.ones(7),np.zeros(7,bool),"KuaiRec",True)
    split = Split(e,"GTS",np.array([0,1,1,1,1,2,2]),{user:np.arange(7)},{},"test")
    space = FactorSpace(np.random.default_rng(1).normal(size=(6,3)),.1,np.arange(6))
    before,_ = prepare(split,space,{i:i for i in range(6)},"world",100,100,np.ones(6),lambda _:None)
    e.positive[2] = True
    e.positive[-1] = True
    after,_ = prepare(split,space,{i:i for i in range(6)},"world",100,100,np.ones(6),lambda _:None)
    a = {r["event"]:r for r in before}; b = {r["event"]:r for r in after}
    for event in [2,3]:
        np.testing.assert_array_equal(a[event]["x"],b[event]["x"])
        np.testing.assert_array_equal(a[event]["context_y"],b[event]["context_y"])
    assert not np.array_equal(a[4]["x"],b[4]["x"])
