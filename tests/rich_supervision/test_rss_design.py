import copy
import pytest
from lewam.rich_supervision.rss_design import select_development,correction_signal


def scores():
    return {w:{p:dict.fromkeys('ABCD',.8) for p in (2,5,10)} for w in (1,5)}


def test_joint_selection_obeys_common_endpoint_and_ties():
    s=scores();before=copy.deepcopy(s)
    assert select_development(s)['passes']==2 and select_development(s)['preservation_weight']==1
    assert s==before
    s[5][5]['D']=.9
    selected=select_development(s)
    assert (selected['passes'],selected['preservation_weight'])==(5,5)
    # A single strong D checkpoint does not supersede the predeclared factorial mean.
    s[1][10].update(C=0,D=1)
    assert select_development(s)['passes']==5


def test_incomplete_or_changed_references_cannot_select_a_model():
    s=scores();del s[5][10]['D']
    with pytest.raises(ValueError):select_development(s)
    s=scores();s[5][2]['A']=.9
    with pytest.raises(ValueError):select_development(s)
    s=scores();s[1][5]['D']=float('nan')
    with pytest.raises(ValueError):select_development(s)
    s=scores();del s[1][5]
    with pytest.raises(ValueError):select_development({5:s[5],1:s[1]})


def pair(i,reset=True,progress=True,stable=True):
    return dict(takeover_id=str(i),partition='train',episode_id=str(i//2),takeover_step=80,restoration_verified=True,
        pair=[dict(arm=arm,steps=n,qualified_success=success,stable_grasp_at_takeover=stable,
            initial_controller_phase=phase) for arm,n,success,phase in
            [('reset',200,reset,'open_raise'),('progress',130,progress,'carry' if stable else 'open_raise')]])


def test_partial_signal_separates_data_amount_coverage_and_outcomes():
    r=correction_signal([pair(0),pair(1,stable=False),pair(2,False,True),pair(3,True,False)])
    assert not r['snapshot_complete'] and r['paired_unfinished_cases']==4
    assert r['outcome_quadrants']==dict(both_success=2,progress_only=1,reset_only=1,both_fail=0)
    assert r['selected_paired_successes']==2 and r['selected_distinct_initializations']==1
    assert r['different_initial_controller_phase']==3 and r['shared_initial_controller_phase']==1
    assert r['exposure_expectations']['progress']['expected_mean_presentations_per_start']>r['exposure_expectations']['reset']['expected_mean_presentations_per_start']
    with pytest.raises(ValueError):correction_signal([pair(0),pair(0)])
