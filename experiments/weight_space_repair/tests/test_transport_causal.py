import numpy as np
from weight_space_repair.transport_causal import command_transform, transport_ready

def test_preclip_scaling_and_noop():
    raw=np.array([2.,-.5,.4,.1,.2,.3,1.])
    scaled=command_transform(raw,dict(coordinates=[0,1],multiplier=.5))
    assert scaled[0]==1. and scaled[1]==-.25
    np.testing.assert_array_equal(scaled[2:],raw[2:])
    np.testing.assert_array_equal(command_transform(raw,dict(coordinates=[0,1],multiplier=1.)),raw)
    assert raw[0]==2.

def test_anchor_uses_only_past_samples():
    samples=[dict(grasp=True,height=.05,peg_xy=.1,on_peg=False) for _ in range(11)]
    assert transport_ready(samples)
    assert not transport_ready(samples[:10])
    samples[-2]['grasp']=False
    assert not transport_ready(samples)
    samples[-2]['grasp']=True;samples[-1]['on_peg']=True
    assert not transport_ready(samples)
