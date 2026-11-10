import json
import pytest
from weight_space_repair.wsp_api import APIBudget, APIStop, ResponsesTransport, audit_response


def response(text='final', identifier='resp_1'):
    return dict(id=identifier, model='gpt-6-astra', status='completed',
        output=[dict(type='reasoning', encrypted_content='synthetic'),
                dict(type='message',role='assistant',content=[dict(type='output_text',text=text)])],
        usage=dict(input_tokens=100,output_tokens=20))


def budget(tmp_path, cap=100):
    return APIBudget(tmp_path/'budget',cap_usd=cap,max_calls=3,max_output_tokens=16000)


def test_continuity_and_no_tools(tmp_path):
    seen=[]
    def send(payload,timeout):
        seen.append(payload)
        return response(identifier=f'resp_{len(seen)}')
    b=budget(tmp_path);t=ResponsesTransport(b,send=send)
    first=t.complete('task');t.complete('feedback',first['audit']['thread_id'])
    assert seen[1]['input'][1]['encrypted_content']=='synthetic'
    assert seen[1]['input'][-1]['content']=='feedback'
    assert seen[0]['tools']==[] and seen[0]['tool_choice']=='none'
    assert seen[0]['reasoning']==dict(effort='max',context='all_turns')
    assert b.calls==2 and b.charged < b.reservation
    with pytest.raises(APIStop):t.complete('wrong','resp_other')
    assert b.calls==2


def test_cap_blocks_before_dispatch(tmp_path):
    calls=[];t=ResponsesTransport(budget(tmp_path,cap=1),send=lambda *a:calls.append(a))
    with pytest.raises(APIStop):t.complete('task')
    assert not calls and t.budget.calls==0


def test_ambiguous_failure_retains_reservation_and_never_retries(tmp_path):
    calls=[]
    def send(*args):
        calls.append(1);raise TimeoutError('secret must not enter receipt')
    b=budget(tmp_path);t=ResponsesTransport(b,send=send)
    for _ in range(2):
        with pytest.raises(APIStop):t.complete('task')
    assert len(calls)==1 and b.failed and b.charged==b.reservation
    assert 'secret' not in (b.directory/'call_0001/failure.json').read_text()
    with pytest.raises(FileExistsError):budget(tmp_path)


@pytest.mark.parametrize('change',[{'model':'other'},{'status':'incomplete'},
    {'output':[{'type':'function_call'}]},{'usage':{}},
    {'output':[dict(type='message',role='assistant',content=[dict(type='refusal')])]}])
def test_invalid_responses_stop(tmp_path,change):
    r=response();r.update(change)
    b=budget(tmp_path);t=ResponsesTransport(b,send=lambda *a:r)
    with pytest.raises(APIStop):t.complete('task')
    assert b.failed and b.charged==b.reservation


def test_api_session_preserves_native_final_gate(tmp_path):
    import hashlib
    from types import SimpleNamespace
    from weight_space_repair.wsp_session import run_session
    b=budget(tmp_path);t=ResponsesTransport(b,send=lambda *a:response())
    requests=tmp_path/'requests';requests.mkdir()
    c=dict(status='authorized_frozen',execution_enabled=True,transport='openai_responses',
        paid_cap_usd=100,max_llm_turns=1,minimum_native_validation_episodes=2,
        require_paired_native_validation=True,prompt_sha256=hashlib.sha256(b'task').hexdigest())
    with pytest.raises(ValueError,match='validated patch'):
        run_session(c,tmp_path/'session',prompt='task',kernel=SimpleNamespace(submission=None),
            service=SimpleNamespace(directory=requests),transport=t)
    assert (tmp_path/'session/turn_0001/audit.json').exists()
    assert not (tmp_path/'session/completion.json').exists()


def test_zero_paid_legacy_contract_cannot_call_api(tmp_path):
    from weight_space_repair.wsp_session import run_session
    calls=[];t=ResponsesTransport(budget(tmp_path),send=lambda *a:calls.append(a))
    with pytest.raises(ValueError,match='explicit API contract'):
        run_session(dict(status='authorized_frozen',execution_enabled=True,paid_cap_usd=0),
                    tmp_path/'session',prompt='task',kernel=None,service=None,transport=t)
    assert not calls


def test_commentary_not_executed_but_preserved_in_history(tmp_path):
    r=response('```python\nprint(2)\n```')
    r['output'][-1]['phase']='final_answer'
    r['output'].insert(1,dict(type='message',role='assistant',phase='commentary',
        content=[dict(type='output_text',text='```python\nprint(1)\n```')]))
    from weight_space_repair.wsp_session import parse_action
    seen=[]
    def send(payload,timeout):
        seen.append(payload);return r
    t=ResponsesTransport(budget(tmp_path),send=send)
    a=t.complete('task')['audit']
    assert parse_action(a['text'])==('python','print(2)\n')
    t.complete('feedback',a['thread_id'])
    assert seen[1]['input'][2]['phase']=='commentary'
    assert seen[1]['input'][3]['phase']=='final_answer'


@pytest.mark.parametrize('phases',[['commentary'],['final_answer','final_answer'],[None,'final_answer'],['unknown']])
def test_ambiguous_phase_rejected(phases):
    r=response();r['output']=[dict(type='message',role='assistant',phase=p,
        content=[dict(type='output_text',text='final')]) for p in phases]
    with pytest.raises(APIStop):audit_response(r)
