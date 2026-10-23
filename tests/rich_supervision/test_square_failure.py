import numpy as np
import pytest
from lewam.rich_supervision.square_failure import classify,action_changes

def test_success_and_native_peg_conditions_take_precedence():
    f=np.zeros((20,4),bool);h=np.zeros(20);xy=np.zeros(20,bool)
    f[5,1]=True;assert classify(f,h,xy)=='peg_region_then_lost'
    f[-1,1]=True;assert classify(f,h,xy)=='peg_region_hand_near'
    f[-1,2:]=True;assert classify(f,h,xy)=='success'

def test_no_invented_grasp_and_distinguish_return_from_transport():
    f=np.zeros((20,4),bool);h=np.zeros(20);xy=np.zeros(20,bool)
    assert classify(f,h,xy)=='no_sustained_grasp_or_raise'
    f[:2,0]=True;assert classify(f,h,xy)=='no_sustained_grasp_or_raise'
    f[2,0]=True;assert classify(f,h,xy)=='contact_without_raise'
    h[4:7]=.05;assert classify(f,h,xy)=='hold_lost_returned_low'
    h[-1]=.05;assert classify(f,h,xy)=='raised_never_near_peg'
    xy[-1]=True;assert classify(f,h,xy)=='raised_near_peg_unfinished'

def test_action_boundaries_and_equal_duration_prefix():
    a=np.zeros((20,7));a[5:10,0]=1
    metrics=action_changes(a,5,limit=10)
    assert metrics['steps']==10 and metrics['plan_boundary_translation_change']==1
    assert metrics['within_plan_translation_change']==0
    assert action_changes(a,1)['within_plan_translation_change'] is None
    with pytest.raises(ValueError):classify(np.zeros((2,3),bool),np.zeros(2),np.zeros(2,bool))
