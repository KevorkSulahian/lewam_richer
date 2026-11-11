import numpy as np
import pytest
from weight_space_repair.grasp_loss_evidence import summarize_trace,loss_indices


def test_pre_event_metrics_exclude_loss_action_and_later_geometry():
    a=np.zeros((30,7));a[:,6]=1
    f=np.zeros((30,4),bool);f[6:12,0]=True;f[22:,0]=True
    h=np.full(30,.05);g=np.zeros((30,8));g[:,0]=np.arange(30)*.001;g[:,3]=.01
    g[12:,3]=99;a[12,:3]=1;a[13,6]=-1
    row=summarize_trace(a,f,h,g)['event']
    assert row['action']==12 and row['pre_window']==[2,11]
    assert row['hand_nut_xy_before_cm']==1
    assert row['translation_command_pre_mean_norm']==0
    assert row['object_xy_speed_pre_cm_s']==pytest.approx(2)
    assert row['relative_xy_speed_pre_cm_s']==pytest.approx(0,abs=1e-10)
    assert row['next_strong_open_action']==13 and row['next_grasp_action']==22


def test_no_event_and_short_window_are_explicit_missingness():
    a=np.zeros((12,7));f=np.zeros((12,4),bool);h=np.zeros(12);g=np.zeros((12,8))
    row=summarize_trace(a,f,h,g)
    assert row['event'] is None and row['absence_reason']
    f[:3,0]=True;h[:]=.05
    assert loss_indices(f,h)==[3]
    row=summarize_trace(a,f,h,g)
    assert row['event'] is None and 'window' in row['absence_reason']
    with pytest.raises(ValueError):summarize_trace(a[:-1],f,h,g)
