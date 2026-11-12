import numpy as np
import pytest
from weight_space_repair.placement_safeguards import GuardConfig, trigger_evidence, GuardedPlacementOracle


def samples():
    return [dict(grasp=True, on_peg=False, height=.06, peg_xy=.02) for _ in range(20)]


def test_trigger_rejects_descent_oscillation_and_late_opportunity():
    s=samples()
    assert trigger_evidence(s,remaining_actions=60)['eligible']
    assert not trigger_evidence(s,remaining_actions=59)['eligible']
    assert not trigger_evidence(s[:19],remaining_actions=400)['eligible']
    for i,v in enumerate(s):v['height']=.09-.03*i/19
    assert not trigger_evidence(s,remaining_actions=100)['eligible']
    s=samples();s[10]['peg_xy']=.029  # equal endpoints do not imply a stall
    assert not trigger_evidence(s,remaining_actions=100)['eligible']
    s=samples();s[-1]['height']=float('nan')
    assert not trigger_evidence(s,remaining_actions=100)['eligible']


def fixture(monkeypatch,aligned=False):
    import weight_space_repair.placement_oracle as old
    import weight_space_repair.placement_safeguards as new
    nut=np.eye(4);nut[2,3]=.065;nut[0,3]=0 if aligned else .025
    state=dict(nut=nut,peg=np.eye(4),eef=np.eye(4),ctrl=None,grasp=True)
    monkeypatch.setattr(old,'scene',lambda _:state)
    monkeypatch.setattr(new,'scene',lambda _:state)
    monkeypatch.setattr(old,'pose_action',lambda c,t,e,g:np.r_[np.zeros(6),g])
    return state,GuardedPlacementOracle(None)


def test_grasp_loss_aborts_before_command_and_never_rearms(monkeypatch):
    state,o=fixture(monkeypatch)
    o.action(None,np.zeros(7));state['grasp']=False
    a,d=o.action(None,np.ones(7)*.2)
    assert d['stop_reason']=='grasp_lost_during_alignment' and o.teacher.ticks==1
    np.testing.assert_allclose(a,.2)
    state['grasp']=True
    a,d=o.action(None,np.ones(7)*.7)
    np.testing.assert_allclose(a,.7);assert o.teacher.ticks==1


def test_alignment_budget_and_release_transition(monkeypatch):
    state,o=fixture(monkeypatch)
    for _ in range(28):assert o.action(None,np.zeros(7))[1]['phase']=='align_lower'
    assert o.action(None,np.zeros(7))[1]['stop_reason']=='alignment_budget'
    state,o=fixture(monkeypatch,True)
    assert o.action(None,np.zeros(7))[1]['next_phase']=='release'
    state['grasp']=False  # loss is expected while opening; do not abort release
    assert o.action(None,np.zeros(7))[1]['phase']=='release'
    for _ in range(58):o.action(None,np.zeros(7))
    assert o.action(None,np.zeros(7))[1]['stop_reason']=='teacher_budget'


def test_invalid_config_and_current_command(monkeypatch):
    with pytest.raises(ValueError):GuardConfig(minimum_remaining_actions=2)
    _,o=fixture(monkeypatch)
    with pytest.raises(ValueError):o.action(None,[float('nan')]*7)
    with pytest.raises(ValueError):o.action(None,[float('inf')]*7)


def test_instrumentation_only_preserves_legacy_commands(monkeypatch):
    from weight_space_repair.placement_oracle import PlacementOracle
    state,_=fixture(monkeypatch,True)
    old=PlacementOracle(None)
    wrapped=GuardedPlacementOracle(None,safeguards=False)
    for i in range(60):
        state['eef'][0,3]=i*.001
        a,log=old.action(None);b,detail=wrapped.action(None,np.zeros(7))
        np.testing.assert_array_equal(a,b)
        assert log['phase']==detail['phase'] and old.phase==wrapped.teacher.phase
        assert set(detail['release_checks'])=={'horizontal','angle','distance_or_ticks'}


def test_adapter_rejects_unknown_arm_without_creating_output(tmp_path):
    from weight_space_repair.placement_guard_screen import episode
    out=tmp_path/'not_created'
    with pytest.raises(ValueError,match='unknown comparison arm'):
        episode(None,None,None,None,None,None,out,'not_an_arm')
    assert not out.exists()
