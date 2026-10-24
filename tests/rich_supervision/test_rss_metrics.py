import numpy as np
import pytest
from lewam.rich_supervision.rss_metrics import compare_policies


def test_noise_and_fit_repetitions_do_not_inflate_case_count():
    base=np.zeros((50,2),bool);candidate=np.zeros((3,50,2),bool)
    candidate[0,:,0]=1
    r=compare_policies(candidate,base)
    assert r['independent_initializations']==50 and r['continuation_fits']==3
    assert np.allclose(r['paired_95percent_case_interval'],[1/6,1/6])
    assert not r['meets_locked_positive_target']  # two continuation seeds did not improve


def test_identical_and_consistently_better_policies():
    base=np.zeros((50,2),bool)
    same=compare_policies(np.zeros((3,50,2),bool),base)
    assert same['difference']==0 and same['paired_95percent_case_interval']==[0,0]
    better=compare_policies(np.ones((3,50,2),bool),base)
    assert better['meets_locked_positive_target'] and better['case_direction_counts']['gained']==50
    with pytest.raises(ValueError):compare_policies(np.ones((3,100),bool),base)
