import numpy as np
import pytest
from lewam.rich_supervision.state_information import *


def scene():
    hand=np.eye(4);hand[:3,3]=[.1,.2,.4];nut=np.eye(4);nut[:3,3]=[.12,.22,.41];peg=np.eye(4);peg[:3,3]=[.3,.1,.3]
    return dict(eef_pose=hand,nut_pose=nut,peg_pose=peg,arm_qpos=np.arange(7)/10,arm_qvel=np.zeros(7),gripper_qpos=[.01,-.01],gripper_qvel=[0,0],grasp=True)


def test_geometry_is_invariant_to_global_frame_and_has_proper_rotation_columns():
    s=scene();a=relative_pose_features(s['eef_pose'],s['nut_pose']);assert np.allclose(a[:3],[.02,.02,.01]);assert np.array_equal(a[3:],[1,0,0,0,1,0])
    frame=np.eye(4);frame[:3,:3]=[[0,-1,0],[1,0,0],[0,0,1]];frame[:3,3]=[2,3,4]
    assert np.allclose(a,relative_pose_features(frame@s['eef_pose'],frame@s['nut_pose']))


@pytest.mark.parametrize('bad',['phase','future_state','native_success','target_action'])
def test_target_or_teacher_controller_information_is_not_an_observation(bad):
    s=scene();s[bad]=0
    with pytest.raises(ValueError):scene_features(s,[0,0,1],[0,0,1])


def test_history_reset_alignment_and_previous_executed_action():
    h=CausalStateHistory()
    with pytest.raises(ValueError):h.observe('a',0,scene())
    h.reset('a');f,p=h.observe('a',0,scene());assert f.shape==(2,59) and p.tolist()==[True,False] and not f[0].any()
    assert f[-1,45:51].tolist()==[0,0,1,0,0,1] and not f[-1,51:].any()
    h.record_action(np.ones(7));f,p=h.observe('a',1,scene());assert not p.any() and f[-1,45:51].tolist()==[0,1,1,0,1,1]
    assert np.array_equal(f[-1,51:58],np.ones(7)) and f[-1,58]==1
    h.reset('b');f,p=h.observe('b',0,scene());assert not f[-1,51:].any() and p[0]


def test_ordering_and_failed_validation_do_not_mutate_causal_history():
    h=CausalStateHistory();h.reset('a');bad=scene();bad['nut_pose'][0,0]=2
    with pytest.raises(ValueError):h.observe('a',0,bad)
    h.observe('a',0,scene())
    for episode,step in [('a',1),('a',0),('b',0)]:
        with pytest.raises(ValueError):h.observe(episode,step,scene())
    with pytest.raises(ValueError):h.record_action(np.ones(7)*2)
    h.record_action(np.zeros(7))
    with pytest.raises(ValueError):h.record_action(np.zeros(7))
    with pytest.raises(ValueError):h.observe('a',2,scene())
    h.observe('a',1,scene())


def test_normalization_cannot_fit_validation_and_keeps_bits():
    h=CausalStateHistory();h.reset('a');a,_=h.observe('a',0,scene());h.record_action(np.zeros(7));b,_=h.observe('a',1,scene())
    rows=np.stack([a[-1],b[-1]])
    with pytest.raises(ValueError):TrainStateStatistics.fit(rows,['train','validation'],{'train'})
    stats=TrainStateStatistics.fit(rows,['train','train'],{'train'})
    transformed=stats.transform(rows);assert np.isfinite(transformed).all() and np.array_equal(transformed[:,DISCRETE],rows[:,DISCRETE])
    assert stats.rows==2 and stats.episodes==('train',)


def test_bad_poses_and_nan_are_rejected():
    s=scene();s['nut_pose'][0,0]=-1
    with pytest.raises(ValueError):scene_features(s,[0,0,1],[0,0,1])
    s=scene();s['arm_qpos'][0]=np.nan
    with pytest.raises(ValueError):scene_features(s,[0,0,1],[0,0,1])


@pytest.mark.parametrize('interval,meaning,positive',[((.06,.12),'meaningful_gain_supported',True),((.01,.03),'meaningful_gain_ruled_out_under_protocol',True),((-.04,.03),'meaningful_gain_ruled_out_under_protocol',False),((-.02,.08),'inconclusive_for_meaningful_gain',False),((-.02,.05),'inconclusive_for_meaningful_gain',False)])
def test_small_positive_effect_is_not_misreported_as_no_benefit(interval,meaning,positive):
    result=classify_effect_interval(*interval);assert result['conclusion']==meaning and result['positive_effect_supported']==positive
    assert not result['universal_no_information_benefit_proved']
