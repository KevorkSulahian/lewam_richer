import pytest

from weight_space_repair.wsp_evidence_index import public_index


def test_index_matches_provenance_without_exposing_identity_or_outcomes():
    observations=[dict(input_trace_sha256='abc',step=198,case_index=2,trajectory_slot=1,
        trajectory_outcome=False)]
    catalog=dict(snapshot_054=dict(kind='snapshot',partition='practice',trace_sha256='abc',step=198,
        trace='/private/rich/source/002/trace.npz'),episode_002=dict(kind='rollout',partition='practice',case={}))
    result=public_index(catalog,observations)
    assert result['snapshot_054']==dict(kind='snapshot',partition='practice',episode_id='episode_002',
        trajectory_slot=1,replan_step=198)
    assert '/private' not in str(result) and 'trajectory_outcome' not in str(result)
    with pytest.raises(ValueError,match='ambiguous'):
        public_index(catalog,observations+[{**observations[0],'case_index':3}])
    with pytest.raises(KeyError):
        public_index(catalog,[{**observations[0],'input_trace_sha256':'wrong'}])
