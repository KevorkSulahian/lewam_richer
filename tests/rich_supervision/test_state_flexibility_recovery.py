import json
from pathlib import Path
import numpy as np
import pytest
from lewam.rich_supervision.state_flexibility_recovery import *


def populations():
    return {'fit':np.ones((4,128),np.float32)*.3,'holdout':np.ones((4,240),np.float32)*.3}


def test_roundoff_is_recorded_but_material_differences_are_rejected():
    a=populations();b={k:v.copy() for k,v in a.items()};b['fit'][0,0]+=1e-7
    r=initial_parity(a,b)
    assert r['passed'] and not r['populations']['fit']['exact']
    assert r['populations']['fit']['max_absolute_difference']>0
    b['fit'][0,0]+=.001
    assert not initial_parity(a,b)['passed']


def test_invalid_inputs_cannot_pass_numerical_guard():
    a=populations()
    for bad in ({'fit':a['fit']},dict(a,fit=a['fit'][:1]),dict(a,fit=a['holdout'])):
        with pytest.raises(ValueError):initial_parity(a,bad)
    a['fit'][0,0]=np.nan
    with pytest.raises(ValueError):initial_parity(populations(),a)


def test_recovery_authority_cannot_retrain_completed_conditions_or_reuse_consumed_scope():
    root=Path(__file__).resolve().parents[2]/'experiments/rich_supervision'
    approved=json.loads((root/'STATE_FLEXIBILITY_RECOVERY_APPROVAL.json').read_text())
    validate_approval(dict(approved,status='approved',user_explicitly_approved=True))
    with pytest.raises(ValueError):validate_approval(json.loads((root/'STATE_FLEXIBILITY_APPROVAL.json').read_text()))
    for key,value in [('new_fits',4),('budget_usd',2.),('gpu_allowed',True),('retries_allowed',1),('status','consumed_complete')]:
        with pytest.raises(ValueError):validate_approval(dict(approved,**{key:value}))
    assert set(MISSING).isdisjoint(REUSED) and len(MISSING)==len(REUSED)==2
