import json,hashlib
import numpy as np
import pytest
from weight_space_repair.recovery_bank_manifest import inspect_collection_episode


def fixture(tmp_path):
    sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
    actions=np.zeros((4,7),dtype=np.float32);actions[1:3,-1]=1
    np.savez(tmp_path/'trace.npz',actions=actions,rgb=np.zeros((5,2,2,3),dtype=np.uint8),states=np.zeros((4,2)))
    np.savez(tmp_path/'raw_commands.npz',raw=np.ones((4,7),dtype=np.float32)*.2)
    (tmp_path/'teacher.json').write_text(json.dumps([dict(step=i,phase='align_lower' if i in [1,2] else 'policy') for i in range(4)]))
    (tmp_path/'stages.json').write_text(json.dumps([{}]*4))
    o=dict(success=True,steps=4,trigger=1,intervention_actions=2,hashes={n:sha(tmp_path/n) for n in ['trace.npz','raw_commands.npz','teacher.json','stages.json']})
    (tmp_path/'outcome.json').write_text(json.dumps(o))
    record=dict(partition='C',index=0,source='original',environment_seed=1,flow_seed=2,horizon=400,directory=str(tmp_path),baseline_success=False,outcome_sha256=sha(tmp_path/'outcome.json'),**{k:'a'*64 for k in ['checkpoint_sha256','config_sha256','candidate_sha256','initial_state_sha256','qualification_sha256']})
    registry=[{k:record[k] for k in ['partition','index','environment_seed','flow_seed','horizon']}]
    return record,registry,{'original':{'collection_enabled':True}},dict(action_mean=[.1]*7,action_std=[2.]*7)


def test_executed_targets_and_phase_ownership(tmp_path):
    args=fixture(tmp_path);r=inspect_collection_episode(*args)
    assert r['category']=='repair' and r['ownership']==['ordinary_policy','teacher','teacher','post_handback_policy']
    assert r['executed_normalized_actions'][1][-1]==.45
    assert not r['training_target_quality_approved']


def test_split_unqualified_and_artifact_tampering_rejected(tmp_path):
    args=fixture(tmp_path);args[0]['partition']='H'
    with pytest.raises(ValueError):inspect_collection_episode(*args)
    args[0]['partition']='C';args[2]['original']['collection_enabled']=False
    with pytest.raises(ValueError):inspect_collection_episode(*args)
    args[2]['original']['collection_enabled']=True
    (tmp_path/'teacher.json').write_text('[]')
    with pytest.raises(ValueError):inspect_collection_episode(*args)
