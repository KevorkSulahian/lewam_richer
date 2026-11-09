import pytest
from weight_space_repair.calibration_format import parse_calibration_action


def test_json_alias_requires_explicit_new_protocol():
    text='```json\n{"kind":"rollout","model":"both","case_ids":["episode_000"]}\n```'
    with pytest.raises(ValueError):parse_calibration_action(text)
    assert parse_calibration_action(text,allow_json_forward=True)[0]=='forward'


@pytest.mark.parametrize('body',[
    '{"kind":"rollout","kind":"snapshot","model":"both","case_ids":["a"]}',
    '{"kind":"rollout","model":"both","case_ids":["a"],"code":"arbitrary"}',
    '{"kind":"rollout","model":"both","case_ids":["a","a"]}',
    '{"kind":"rollout","model":"both","case_ids":["a"],"capture_attention":true}',
    '[]'])
def test_alias_rejects_ambiguous_or_unsupported_requests(body):
    with pytest.raises(ValueError):parse_calibration_action('```json\n'+body+'\n```',allow_json_forward=True)


@pytest.mark.parametrize('enabled,case,expected', [(False,'ep','parse_stop'),(True,'sealed','admission_stop'),(True,'ep','submitted')])
def test_real_session_json_alias_still_uses_guarded_dispatch(tmp_path,enabled,case,expected):
    import hashlib
    import json
    from types import SimpleNamespace
    from weight_space_repair.wsp_session import run_session
    from weight_space_repair.wsp_store import patch_identity
    from weight_space_repair.calibration_service import CalibrationService
    from weight_space_repair.calibration_preparation import ExposureRegistry
    patch=tmp_path/'patch';patch.mkdir();(patch/'manifest.json').write_text('{"base_sha256":"synthetic","tensors":{}}')
    registry=ExposureRegistry([dict(id='ep',environment='square',environment_seed=1,flow_seed=2,partition='discovery',exposures=[])])
    calls=[]
    service=CalibrationService(tmp_path/'requests',registry=registry,episode_mapping={'ep':'ep'},execution_enabled=True,
        case_catalog={'ep':dict(kind='rollout',partition='practice',case=dict(environment_seed=1,flow_seed=2))},
        budgets={'snapshot':0,'rollout':2},backend=lambda r:calls.append(r) or {'synthetic':True},candidate_identity=lambda:patch_identity(patch))
    class Transport:
        index=0
        def complete(self,*args):
            text=('```json\n'+json.dumps(dict(kind='rollout',model='both',case_ids=[case]))+'\n```') if self.index==0 else 'final'
            self.index+=1
            rows=[dict(type='thread.started',thread_id='00000000-0000-0000-0000-000000000001'),dict(type='turn.started'),dict(type='item.completed',item=dict(type='agent_message',text=text)),dict(type='turn.completed',usage=dict(input_tokens=1,output_tokens=1))]
            return dict(returncode=0,stdout='\n'.join(map(json.dumps,rows)))
    c=dict(status='authorized_frozen',execution_enabled=True,paid_cap_usd=0,prompt_sha256=hashlib.sha256(b'task').hexdigest(),max_llm_turns=2,minimum_native_validation_episodes=1,require_paired_native_validation=True,allow_json_forward=enabled)
    def execute():return run_session(c,tmp_path/'session',prompt='task',kernel=SimpleNamespace(submission=patch),service=service,transport=Transport())
    if expected=='submitted':
        assert execute()=='final' and len(calls)==1
        record=json.loads((tmp_path/'requests/turn_0001.json').read_text());assert record['units']==2
    else:
        with pytest.raises((ValueError,KeyError)):execute()
        assert not calls


def test_enabled_prompt_has_literal_forward_example():
    from weight_space_repair.calibration_live import activate_calibration_prompt
    draft='STATUS. Frozen preparation only; execution requires a separately authorized native-qualified launcher.'
    old=activate_calibration_prompt(draft)
    new=activate_calibration_prompt(draft,allow_json_forward=True)
    assert '```forward\n' in new and 'json fence is also accepted' in new
    assert 'json fence' not in old
