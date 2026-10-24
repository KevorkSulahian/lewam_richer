import numpy as np
import pytest
from lewam.rich_supervision.rss_fitting import *


def test_case_balanced_events_and_matched_quantiles():
    events=[supplementary_event(i,7,7) for i in range(100)]
    counts=np.bincount([r[0] for r in events],minlength=7)
    assert counts.max()-counts.min()<=1
    assert events==[supplementary_event(i,7,7) for i in range(100)]
    assert all(0<=u<1 for _,u,_ in events)
    assert supplementary_count(17180,10)==57280


def test_fit_keys_and_source_mapping_are_explicit():
    assert fit_key('D',7,5)=='D_s7_w5' and source_arm('C')=='reset'
    assert source_arm('balanced')=='progress'
    with pytest.raises(ValueError):fit_key('A',7,1)
    with pytest.raises(ValueError):fit_key('D',7,0)
    assert len(set(anchor_order(17180,7,0)))==17180


def test_missing_human_review_never_unlocks_fits():
    with pytest.raises(ValueError):human_gate({},'x')
    receipt=dict(status='complete',completion_gate=True,review_count=40,manifest_sha256='x',archive_readback=[{'sha256':'verified'}])
    assert human_gate(receipt,'x')
    with pytest.raises(ValueError):human_gate(receipt,'other-manifest')
