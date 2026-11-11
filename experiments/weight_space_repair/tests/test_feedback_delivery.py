import hashlib
import json
from types import SimpleNamespace
import pytest
import torch
from weight_space_repair.feedback_delivery import render_rollout_feedback
from weight_space_repair.wsp_session_v2 import run_session
from weight_space_repair.wsp_service import ForwardService
from weight_space_repair.wsp_api import APIBudget, ResponsesTransport
from weight_space_repair.wsp_store import WeightStore, PatchLimits, patch_identity
from weight_space_repair.checkpoints import sha256_file


def outcomes():
    return {f'case_{i}':{label:dict(native_success=success,steps=100,
        trace_sha256=str(i)*64,trace_result_array=f'{i}_{label}.npz',details='x'*12000)
        for label,success in [('original',a),('edited',b)]}
        for i,(a,b) in enumerate([(False,True),(True,False),(False,False),(False,True)])}


def test_integrated_driver_delivers_all_outcomes_to_next_model_turn(tmp_path):
    checkpoint=tmp_path/'base.pt';torch.save({'bias':torch.zeros(7)},checkpoint)
    store=WeightStore(checkpoint,expected_sha256=sha256_file(checkpoint),editable=['bias'],limits=PatchLimits(7,1.,5.,10.))
    patch=tmp_path/'patch';store.export(patch);identity=patch_identity(patch)
    result=outcomes();request=dict(kind='rollout',model='both',case_ids=list(result))
    service=ForwardService(tmp_path/'requests',execution_enabled=True,
        case_catalog={k:dict(partition='practice',kind='rollout') for k in result},
        budgets=dict(snapshot=0,rollout=8),backend=lambda r:result,candidate_identity=lambda:identity)
    sent=[]
    def send(payload,timeout):
        sent.append(payload)
        answer='```forward\n'+json.dumps(request)+'\n```' if len(sent)==1 else 'No retained repair; unchanged submission.'
        return dict(status='completed',model='gpt-6-astra',id=f'resp_{len(sent)}',
            usage=dict(input_tokens=10,output_tokens=10),output=[dict(type='message',role='assistant',phase='final_answer',
            content=[dict(type='output_text',text=answer)])])
    transport=ResponsesTransport(APIBudget(tmp_path/'budget',cap_usd=100,max_calls=2,max_output_tokens=16000),send=send)
    prompt='Synthetic task; no real dispatch'
    contract=dict(feedback_protocol='complete_outcomes_v1',status='authorized_frozen',execution_enabled=True,
        transport='openai_responses',paid_cap_usd=100,max_llm_turns=2,minimum_native_validation_episodes=2,
        require_paired_native_validation=True,prompt_sha256=hashlib.sha256(prompt.encode()).hexdigest(),
        feedback_character_limit=10000)
    run_session(contract,tmp_path/'session',prompt=prompt,kernel=SimpleNamespace(submission=patch),service=service,transport=transport)
    delivered=json.loads(sent[1]['input'][-1]['content'])
    assert len(delivered['outcomes'])==4
    assert delivered['paired_summary']==dict(cases=4,original_successes=1,edited_successes=2,repairs=2,regressions=1)
    assert delivered['candidate_sha256']==identity
    assert delivered['outcomes'][-1]['models']['edited']['native_success'] is True
    assert len(sent)==2
    assert json.loads((tmp_path/'session/completion.json').read_text())['edited_policy_validation_episodes']==4


def test_fail_closed_on_missing_outcomes_small_cap_and_legacy_contract(tmp_path):
    result=outcomes();request=dict(kind='rollout',model='both',case_ids=list(result))
    with pytest.raises(ValueError):render_rollout_feedback(request,result,candidate_sha256='a'*64,maximum_characters=50)
    del result['case_3']['edited']
    with pytest.raises(ValueError):render_rollout_feedback(request,result,candidate_sha256='a'*64)
    with pytest.raises(PermissionError):run_session({},tmp_path/'forbidden',prompt='',kernel=None,service=None,transport=None)
    assert not (tmp_path/'forbidden').exists()


def test_launcher_refuses_prepared_and_old_protocols(tmp_path):
    from weight_space_repair.calibration_live_v2 import run
    p=tmp_path/'contract.json';p.write_text('{}')
    with pytest.raises(PermissionError):run(p,tmp_path/'out')
    p.write_text(json.dumps(dict(feedback_protocol='complete_outcomes_v1',transport='openai_responses',status='prepared_disabled')))
    with pytest.raises(ValueError):run(p,tmp_path/'out')
    assert not (tmp_path/'out').exists()
