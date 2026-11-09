import hashlib
import json
from types import SimpleNamespace
import pytest
from weight_space_repair.calibration_live import activate_calibration_prompt
from weight_space_repair.wsp_session import run_session
from weight_space_repair.wsp_store import patch_identity


def test_activation_requires_exact_prepared_status():
    with pytest.raises(ValueError): activate_calibration_prompt('arbitrary prompt')
    text=activate_calibration_prompt('STATUS. Frozen preparation only; execution requires a separately authorized native-qualified launcher.')
    assert 'model=both' in text and 'no sealed endpoint' in text


@pytest.mark.parametrize('model,cases,accepted', [('edited',['a','b'],False),('both',['a'],False),('both',['a','b'],True)])
def test_final_requires_two_distinct_paired_cases(tmp_path,model,cases,accepted):
    patch=tmp_path/'patch';patch.mkdir();(patch/'manifest.json').write_text('{"base_sha256":"synthetic","tensors":{}}')
    requests=tmp_path/'requests';requests.mkdir()
    record=dict(status='complete',kind='rollout',candidate_sha256=patch_identity(patch),request=dict(model=model,case_ids=cases))
    for i in range(2):(requests/f'{i}.json').write_text(json.dumps(record))
    class Transport:
        def complete(self,*args):
            rows=[dict(type='thread.started',thread_id='00000000-0000-0000-0000-000000000001'),dict(type='turn.started'),dict(type='item.completed',item=dict(type='agent_message',text='final')),dict(type='turn.completed',usage=dict(input_tokens=1,output_tokens=1))]
            return dict(returncode=0,stdout='\n'.join(map(json.dumps,rows)))
    c=dict(status='authorized_frozen',execution_enabled=True,paid_cap_usd=0,prompt_sha256=hashlib.sha256(b'task').hexdigest(),max_llm_turns=1,minimum_native_validation_episodes=2,require_paired_native_validation=True)
    def execute():return run_session(c,tmp_path/'session',prompt='task',kernel=SimpleNamespace(submission=patch),service=SimpleNamespace(directory=requests),transport=Transport())
    if accepted:assert execute()=='final'
    else:
        with pytest.raises(ValueError,match='required native validation'):execute()
