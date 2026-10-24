import numpy as np
import pytest
from lewam.rich_supervision.rss_reference import reference_indices,InvalidReference


def test_contact_before_closing_does_not_crash_or_become_reference_grasp():
    a=np.zeros((20,7));a[:,6]=-1;a[10:17,6]=1
    grasp=np.zeros(20,bool);grasp[2:5]=True;grasp[11:14]=True
    height=np.zeros(20);height[15:]=.07
    assert reference_indices(a,grasp,height)==dict(close_index=10,grasp_index=13,lift_index=15,release_index=16)


def test_previously_valid_reference_keeps_exact_indices():
    a=np.zeros((20,7));a[:,6]=-1;a[2:10,6]=1
    grasp=np.zeros(20,bool);grasp[3:6]=True
    height=np.zeros(20);height[8:]=.07
    assert reference_indices(a,grasp,height)==dict(close_index=2,grasp_index=5,lift_index=8,release_index=9)


def test_incomplete_reference_is_explicit_not_an_index_error():
    a=np.zeros((20,7));a[:,6]=-1
    with pytest.raises(InvalidReference,match='closing command'):reference_indices(a,np.ones(20,bool),np.zeros(20))
    a[10:,6]=1;g=np.zeros(20,bool);g[2:5]=1
    with pytest.raises(InvalidReference,match='after a closing'):reference_indices(a,g,np.zeros(20))
