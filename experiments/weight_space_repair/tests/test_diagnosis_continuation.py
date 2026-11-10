import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace
import pytest
from weight_space_repair.checkpoints import sha256_file


def module():
    p=Path(__file__).parents[1]/'three_stage_20261110/diagnosis_v2.py'
    s=importlib.util.spec_from_file_location('diagnosis_v2',p)
    m=importlib.util.module_from_spec(s);s.loader.exec_module(m);return m


def test_refused_cell_is_counted_without_execution(tmp_path):
    m=module();calls=[]
    k=SimpleNamespace(calls=0,limit=2,run=lambda code:calls.append(code) or {'ok':True})
    assert m.guarded_kernel_run(k,'print(save_edit.__doc__)',tmp_path)['executed'] is False
    assert k.calls==1 and calls==[]
    assert m.guarded_kernel_run(k,'print(1)',tmp_path)['ok']
    assert calls==['print(1)']
    k.calls=2
    with pytest.raises(ValueError):m.guarded_kernel_run(k,'print(1)',tmp_path)


def test_continuation_refuses_ambiguity_overrun_and_attempted_audit(tmp_path):
    m=module();parent=tmp_path/'parent';(parent/'api_budget').mkdir(parents=True)
    b=parent/'api_budget/budget.json';b.write_text(json.dumps(dict(failed=False,calls=2,conservative_charged_usd=1.25)))
    (parent/'failure.json').write_text('{}')
    sessions=[dict(id=f'n_{i}',checkpoint=f'copy_{i}') for i in range(4)]
    (parent/'intent.json').write_text(json.dumps(dict(contract=dict(sessions=sessions))))
    (parent/'n_0').mkdir()
    c=dict(previous_output=str(parent),previous_budget_sha256=sha256_file(b),
        proposed_paid_cap_usd=98.75,maximum_calls=36,sessions=sessions[1:])
    m.validate_continuation(c)
    with pytest.raises(ValueError):m.validate_continuation({**c,'proposed_paid_cap_usd':100})
    with pytest.raises(ValueError):m.validate_continuation({**c,'sessions':sessions[:3]})
    b.write_text(json.dumps(dict(failed=True,calls=2,conservative_charged_usd=1.25)))
    with pytest.raises(ValueError):m.validate_continuation({**c,'previous_budget_sha256':sha256_file(b)})


def test_feedback_preserves_every_outcome_before_optional_details():
    p=Path(__file__).parents[1]/'three_stage_20261110/complete_feedback.py'
    s=importlib.util.spec_from_file_location('complete_feedback',p)
    m=importlib.util.module_from_spec(s);s.loader.exec_module(m)
    request=dict(kind='rollout',model='both',case_ids=['a','b','c','d'])
    result={case:{label:dict(native_success=(case=='d' and label=='edited'),steps=400,
        trace_sha256='f'*64,trace_result_array=f'{case}_{label}.npz',samples='x'*10000)
        for label in ['original','edited']} for case in request['case_ids']}
    feedback=json.loads(m.render_rollout_feedback(request,result,candidate_sha256='a'*64))
    assert len(feedback['outcomes'])==4 and 'details' not in feedback
    assert feedback['outcomes'][-1]['models']['edited']['native_success'] is True
    assert feedback['candidate_sha256']=='a'*64
    with pytest.raises(ValueError):m.render_rollout_feedback(request,result,candidate_sha256='a'*64,maximum_characters=20)
    del result['d']
    with pytest.raises(ValueError):m.render_rollout_feedback(request,result,candidate_sha256='a'*64)
