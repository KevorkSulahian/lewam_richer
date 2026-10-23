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
