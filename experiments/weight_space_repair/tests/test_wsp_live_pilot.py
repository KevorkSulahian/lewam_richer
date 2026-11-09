import json
import pytest

from weight_space_repair.wsp_live_pilot import render_prompt,run,episode_deadline


def test_episode_deadline_is_explicit_but_cannot_expand_remaining_session_time():
    assert episode_deadline({},600,2)==90
    assert episode_deadline(dict(maximum_episode_seconds=180),600,2)==180
    assert episode_deadline(dict(maximum_episode_seconds=180),100,2)==50
    for bad in (0,-1,float('nan'),float('inf'),True):
        with pytest.raises(ValueError,match='positive finite'):
            episode_deadline(dict(maximum_episode_seconds=bad),600,2)


def test_invalid_episode_deadline_stops_before_runtime_or_cli(tmp_path,monkeypatch):
    monkeypatch.delenv('OPENAI_API_KEY',raising=False);monkeypatch.delenv('OPENAI_BASE_URL',raising=False)
    contract=tmp_path/'contract.json'
    contract.write_text(json.dumps(dict(status='authorized_frozen',paid_cap_usd=0,
        sessions=[dict(limits=dict(maximum_episode_seconds=0,maximum_seconds=1200))])))
    with pytest.raises(ValueError,match='positive finite'):
        run(contract,tmp_path/'forbidden')
    assert not (tmp_path/'forbidden').exists()


def test_execution_prompt_contains_actual_limits_and_cases_not_draft_instructions():
    draft=('Kernel resource limits and cumulative patch limits come from the frozen execution contract; '
           'all current setup documents are disabled drafts. Budgets are fixed before a run. '
           'No execution is authorized by this draft prompt.')
    limits=dict(kernel_code_runs=12,cell_timeout_seconds=120,patch_limits=dict(max_changed_parameters=100),
        snapshot_policy_predictions=32,practice_policy_episodes=8,max_llm_turns=20,
        minimum_native_validation_episodes=2)
    prompt=render_prompt(draft,limits,dict(episode_000=dict(kind='rollout')))
    assert 'disabled drafts' not in prompt and 'No execution is authorized' not in prompt
    assert 'episode_000' in prompt and '32 policy-snapshot' in prompt and '8 policy episodes' in prompt
    assert 'at least 2 edited-policy' in prompt
    with pytest.raises(ValueError,match='unexpected prepared prompt'):
        render_prompt('changed unknown template',limits,{})


def test_live_pilot_requires_completed_native_qualification_before_output(tmp_path,monkeypatch):
    monkeypatch.delenv('OPENAI_API_KEY',raising=False);monkeypatch.delenv('OPENAI_BASE_URL',raising=False)
    root=tmp_path/'qualification';root.mkdir()
    (root/'completion.json').write_text(json.dumps(dict(status='incomplete')))
    contract=tmp_path/'contract.json'
    contract.write_text(json.dumps(dict(status='authorized_frozen',paid_cap_usd=0,qualification_root=str(root))))
    with pytest.raises(ValueError,match='qualification incomplete'):
        run(contract,tmp_path/'forbidden')
    assert not (tmp_path/'forbidden').exists()


def test_subscription_pilot_refuses_api_environment_without_exposing_value(tmp_path,monkeypatch):
    monkeypatch.setenv('OPENAI_API_KEY','synthetic-not-a-credential')
    contract=tmp_path/'contract.json';contract.write_text(json.dumps(dict(status='authorized_frozen',paid_cap_usd=0)))
    with pytest.raises(ValueError,match='API key/base URL') as error:
        run(contract,tmp_path/'forbidden')
    assert 'synthetic-not-a-credential' not in str(error.value)


def test_feedback_gate_stops_live_calls_before_setup_or_output(tmp_path,monkeypatch):
    from weight_space_repair.checkpoints import sha256_file
    monkeypatch.delenv('OPENAI_API_KEY',raising=False);monkeypatch.delenv('OPENAI_BASE_URL',raising=False)
    native=tmp_path/'native';native.mkdir();(native/'completion.json').write_text('{"status":"complete"}')
    feedback=tmp_path/'feedback';feedback.mkdir();(feedback/'completion.json').write_text('{"status":"incomplete"}')
    contract=tmp_path/'contract.json'
    contract.write_text(json.dumps(dict(status='authorized_frozen',paid_cap_usd=0,
        qualification_root=str(native),qualification_sha256=sha256_file(native/'completion.json'),
        feedback_qualification_root=str(feedback))))
    with pytest.raises(ValueError,match='feedback qualification incomplete'):
        run(contract,tmp_path/'forbidden')
    assert not (tmp_path/'forbidden').exists()
