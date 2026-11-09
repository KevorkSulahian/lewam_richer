import numpy as np
import pytest
from weight_space_repair.calibration_service import CalibrationService
from weight_space_repair.calibration_preparation import ExposureRegistry
from weight_space_repair.calibration_packs import trace_events, digest


def registry(partition='discovery'):
    return ExposureRegistry([dict(id='ep',environment='square',environment_seed=1,flow_seed=2,partition=partition,exposures=[])])


def service(tmp_path, reg, backend, seed=1):
    return CalibrationService(tmp_path,registry=reg,episode_mapping={'ep':'ep'},execution_enabled=True,
        case_catalog={'ep':dict(kind='rollout',partition='practice',case=dict(environment_seed=seed,flow_seed=2))},
        budgets={'snapshot':0,'rollout':2},backend=backend)


def test_confirmation_rejected_before_dispatch(tmp_path):
    calls=[]
    with pytest.raises(PermissionError):
        service(tmp_path,registry('confirmation'),lambda r:calls.append(r))
    assert calls==[] and list(tmp_path.iterdir())==[]


def test_seed_mismatch_rejected(tmp_path):
    with pytest.raises(ValueError, match='seed'):
        service(tmp_path,registry(),lambda r:{},seed=3)


def test_counted_pair_and_idempotence(tmp_path):
    calls=[]
    s=service(tmp_path,registry(),lambda r:calls.append(r) or {'ok':True})
    request=dict(kind='rollout',model='both',case_ids=['ep'])
    assert s.dispatch('one',request)==s.dispatch('one',request)
    assert len(calls)==1
    with pytest.raises(ValueError,match='exhausted'):
        s.dispatch('two',request)


def test_saved_events_have_matching_replan_and_integrity(tmp_path):
    p=tmp_path/'trace.npz';a=np.zeros((6,7));a[:3,6]=-1;a[3:,6]=1
    np.savez(p,actions=a,replan_step=np.array([0,2,4]),chunk=np.arange(63).reshape(3,3,7),rgb=np.zeros((7,2,2,3),dtype=np.uint8))
    events=trace_events(p,digest(p))
    e=next(e for e in events if e['action_index']==3)
    assert e['replan_step']==2 and e['predicted_chunk_normalized'][0][0]==21
    assert e['evidence_kind']=='observation'
    with pytest.raises(ValueError,match='hash'):
        trace_events(p,'0'*64)
