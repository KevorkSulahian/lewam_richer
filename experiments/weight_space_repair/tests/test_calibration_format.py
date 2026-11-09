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
