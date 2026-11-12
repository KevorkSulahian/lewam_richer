import numpy as np
from weight_space_repair.grasp_only_teacher import GraspLossOnlyOracle


def fixture(monkeypatch):
    import weight_space_repair.placement_oracle as old
    import weight_space_repair.placement_safeguards as guards
    nut=np.eye(4);nut[0,3]=.025;nut[2,3]=.065
    state=dict(nut=nut,peg=np.eye(4),eef=np.eye(4),ctrl=None,grasp=True)
    monkeypatch.setattr(old,'scene',lambda _:state)
    monkeypatch.setattr(guards,'scene',lambda _:state)
    monkeypatch.setattr(old,'pose_action',lambda c,t,e,g:np.r_[np.zeros(6),g])
    return state,GraspLossOnlyOracle(None)


def test_continues_beyond_28_but_never_beyond_60(monkeypatch):
    _,oracle=fixture(monkeypatch)
    for _ in range(60):assert oracle.action(None,np.zeros(7))[1]['phase']=='align_lower'
    command,detail=oracle.action(None,np.ones(7)*.4)
    assert detail['stop_reason']=='teacher_budget' and oracle.teacher.ticks==60
    np.testing.assert_allclose(command,.4)


def test_grasp_loss_still_stops_after_old_cutoff(monkeypatch):
    state,oracle=fixture(monkeypatch)
    for _ in range(30):oracle.action(None,np.zeros(7))
    state['grasp']=False
    assert oracle.action(None,np.zeros(7))[1]['stop_reason']=='grasp_lost_during_alignment'
    state['grasp']=True
    assert oracle.action(None,np.zeros(7))[1]['phase']=='policy'
    assert oracle.teacher.ticks==30
