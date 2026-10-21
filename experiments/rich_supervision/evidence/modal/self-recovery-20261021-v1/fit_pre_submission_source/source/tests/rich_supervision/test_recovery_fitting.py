import numpy as np
import pytest
from lewam.rich_supervision.recovery_fitting import temporal_rows, qualifying_records


def test_temporal_rows_pad_only_before_start_and_mask_real_episode_end():
    h,p,a,v,f,fv = temporal_rows(8,0)
    assert h == [0,0] and p == [True,False] and f == 5 and fv
    np.testing.assert_array_equal(v,[True]*7+[False]*3)
    h,p,a,v,f,fv = temporal_rows(8,6)
    assert h == [5,6] and p == [False,False] and f == 7 and not fv
    np.testing.assert_array_equal(v,[True]+[False]*9)
    assert a[0] == 6 and a.max() == 6
    with pytest.raises(ValueError): temporal_rows(8,7)


def test_success_without_matching_control_cannot_supply_actions():
    row = dict(perturbed=True,native_success=True,control_success=False,
        disturbance_eef_displacement_m=.02,finite_actions=True,max_action_absolute=1.,
        persistent_success=True,success_before_correction=False)
    assert not qualifying_records([row])
    row['control_success'] = True; assert qualifying_records([row]) == [row]
    row['success_before_correction'] = True; assert not qualifying_records([row])
