from types import SimpleNamespace
import numpy as np
import pytest
from lewam.rich_supervision.square_corrections import pose,pose_action,qualification_gate

def test_pose_action_units_world_and_rotated_base():
    from scipy.spatial.transform import Rotation
    current=pose([0,0,0],np.eye(3));target=pose([.01,-.02,.03],Rotation.from_rotvec([.1,0,0]).as_matrix())
    ctrl=SimpleNamespace(output_max=np.array([.05]*3+[.5]*3),output_min=-np.array([.05]*3+[.5]*3),input_min=-np.ones(6),input_max=np.ones(6),input_ref_frame='world')
    np.testing.assert_allclose(pose_action(ctrl,target,current,1),[.2,-.4,.6,.2,0,0,1],atol=1e-7)
    ctrl.input_ref_frame='base';ctrl.origin_ori=Rotation.from_euler('z',90,degrees=True).as_matrix()
    np.testing.assert_allclose(pose_action(ctrl,target,current,-1),[-.4,-.2,.6,0,-.2,0,-1],atol=1e-7)

def population():
    return [dict(episode_id=f'demo_{i}',kind=k,qualified_success=True,miss_displacement_m=.01) for i in range(16) for k in ('control','miss')]

def test_gate_requires_physical_miss_and_paired_success():
    rows=population();assert qualification_gate(rows)['passed']
    for r in rows:
        if r['kind']=='miss' and int(r['episode_id'].split('_')[1])<5:r['miss_displacement_m']=.001
    assert not qualification_gate(rows)['passed']

def test_gate_rejects_duplicate_or_mismatched_sources():
    rows=population();rows[-1]=rows[-3].copy()
    with pytest.raises(ValueError):qualification_gate(rows)

def test_windows_exclude_policy_actions_and_require_valid_future():
    from lewam.rich_supervision.square_corrections import corrective_starts
    heights=np.zeros(180);heights[150:]=.05
    rows=corrective_starts(heights,120,180)
    assert rows.min()==120 and rows.max()==160 and len(rows)==41
    assert not len(corrective_starts(np.zeros(180),120,180))
    with pytest.raises(ValueError):corrective_starts(heights,None,180)

def test_success_filter_requires_clean_control_and_train_membership():
    from lewam.rich_supervision.square_corrections import select_corrections
    controls=[dict(episode_id=f'demo_{i}',qualified_success=True) for i in range(16)]
    rows=[dict(episode_id=c['episode_id'],flow_seed=70007,qualified_success=True,eligible_failed_pickup=True) for c in controls]
    selected,gate=select_corrections(rows,controls,[c['episode_id'] for c in controls]);assert gate['passed'] and len(selected)==16
    controls[0]['qualified_success']=False
    selected,_=select_corrections(rows,controls,[c['episode_id'] for c in controls]);assert len(selected)==15
    with pytest.raises(ValueError):select_corrections(rows,controls,['demo_0'])

def test_matched_full_pass_schedule_and_minimum_corrective_coverage():
    from lewam.rich_supervision.square_corrections import fit_schedule
    coverage=np.zeros(6144,np.uint32)
    for epoch in range(20):
        anchor,extra=fit_schedule(17180,6144,epoch)
        assert np.array_equal(np.sort(anchor),np.arange(17180)) and len(extra)==358*16
        np.add.at(coverage,extra,1)
    assert coverage.min()==18 and coverage.max()==19

def test_source_pin_matches_existing_completed_pass120_audit():
    import json
    from pathlib import Path
    from lewam.rich_supervision.square_corrections import SOURCE_SHA,CONFIG_SHA
    audit=Path(__file__).resolve().parents[2]/'experiments/rich_supervision/evidence/modal/square-score-20261023-v1/checkpoint_verification.json'
    rows=json.loads(audit.read_text())['checkpoints']
    assert SOURCE_SHA==rows['vanilla_p120']['sha256'] and SOURCE_SHA!=rows['vanilla_p60']['sha256']
    assert CONFIG_SHA==rows['vanilla_p120']['config_sha256']

def test_report_verifies_recorder_state_digest_with_shape_and_dtype():
    import hashlib
    from lewam.rich_supervision.square_corrections import verify_rollout_trace
    from lewam.rich_supervision.replay import array_sha256
    trace=dict(actions=np.zeros((2,7),np.float32),states=np.zeros((2,45),np.float64),success=np.zeros(2,bool))
    record=dict(steps=2,success=False,initial=dict(state=array_sha256(trace['states'][0])))
    assert record['initial']['state']!=hashlib.sha256(trace['states'][0].tobytes()).hexdigest()
    verify_rollout_trace(trace,record)
    trace['states'][0,1]=1
    with pytest.raises(ValueError):verify_rollout_trace(trace,record)
