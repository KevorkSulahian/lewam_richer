import hashlib
import json

import pytest
import torch

from weight_space_repair.checkpoints import sha256_file
from weight_space_repair.wsp_api_bounded import PUBLISHED_RATES_20261113, BoundedResponsesTransport, SharedLedger
from weight_space_repair.wsp_service import ForwardService
from weight_space_repair.wsp_session_v3 import FINAL_NOTICE, run_session
from weight_space_repair.wsp_store import PatchLimits, WeightStore, patch_identity

PROMPT = 'Synthetic repair task; no real dispatch'


def outcomes():
    return {f'case_{i}': {label: dict(native_success=success, steps=100, trace_sha256=str(i) * 64,
                                      trace_result_array=f'{i}_{label}.npz')
                          for label, success in [('original', a), ('edited', b)]}
            for i, (a, b) in enumerate([(False, True), (True, False), (False, False), (False, True)])}


def setup(tmp_path, replies, *, cap=10.0, turns=4, edited=True, send=None):
    checkpoint = tmp_path / 'base.pt'
    torch.save({'bias': torch.zeros(7)}, checkpoint)
    store = WeightStore(checkpoint, expected_sha256=sha256_file(checkpoint), editable=['bias'],
                        limits=PatchLimits(7, 1., 5., 10.))
    if edited:
        store.save_edit('bias', torch.tensor([0.5, 0, 0, 0, 0, 0, 0.]))
    patch = tmp_path / 'patch'
    store.export(patch)
    identity = patch_identity(patch)
    result = outcomes()
    service = ForwardService(tmp_path / 'requests', execution_enabled=True,
        case_catalog={k: dict(partition='practice', kind='rollout') for k in result},
        budgets=dict(snapshot=0, rollout=8), backend=lambda r: result, candidate_identity=lambda: identity)
    sent = []

    def default_send(payload, timeout):
        sent.append(payload)
        return dict(status='completed', model='gpt-6-astra', id=f'resp_{len(sent)}',
                    usage=dict(input_tokens=100, output_tokens=50),
                    output=[dict(type='message', role='assistant', phase='final_answer',
                                 content=[dict(type='output_text', text=replies[len(sent) - 1])])])

    ledger = SharedLedger(tmp_path / 'ledger', aggregate_cap_usd=cap, rates=PUBLISHED_RATES_20261113,
                          sessions=dict(original_E=dict(cap_usd=cap, max_calls=12)), create=True)
    transport = BoundedResponsesTransport(ledger, 'original_E', max_output_tokens=16000,
        max_initial_prompt_bytes=80000, max_feedback_bytes=12000, receipts=tmp_path / 'receipts',
        send=send or default_send)
    contract = dict(feedback_protocol='complete_outcomes_v1', status='authorized_frozen', execution_enabled=True,
        transport='openai_responses_bounded', session_id='original_E', session_cap_usd=cap, max_llm_turns=turns,
        minimum_native_validation_episodes=4, feedback_byte_cap=12000, reserved_final_practice_units=4,
        prompt_sha256=hashlib.sha256(PROMPT.encode()).hexdigest())
    kernel = type('K', (), dict(submission=patch, run=lambda self, code: dict(ok=True, executed=True)))()
    return contract, kernel, service, transport, sent, identity, ledger


ROLLOUT = '```forward\n' + json.dumps(dict(kind='rollout', model='both', case_ids=list(outcomes()))) + '\n```'


def endpoint(tmp_path):
    return json.loads((tmp_path / 'session/endpoint.json').read_text())


def test_complete_feedback_then_valid_edited_submission(tmp_path):
    c, k, s, t, sent, identity, _ = setup(tmp_path, [ROLLOUT, 'Kept the 0.5 bias edit.'])
    run_session(c, tmp_path / 'session', prompt=PROMPT, kernel=k, service=s, transport=t)
    delivered = json.loads(sent[1]['input'][-1]['content'])
    assert delivered['paired_summary'] == dict(cases=4, original_successes=1, edited_successes=2, repairs=2,
                                               regressions=1)
    assert endpoint(tmp_path)['endpoint_class'] == 'valid_edited'
    completion = json.loads((tmp_path / 'session/completion.json').read_text())
    assert completion['candidate_sha256'] == identity and completion['edited_policy_validation_episodes'] == 4


def test_unchanged_submission_is_its_own_class(tmp_path):
    c, k, s, t, *_ = setup(tmp_path, [ROLLOUT, 'Unchanged.'], edited=False)
    run_session(c, tmp_path / 'session', prompt=PROMPT, kernel=k, service=s, transport=t)
    assert endpoint(tmp_path)['endpoint_class'] == 'valid_unchanged'


def test_final_without_any_cell_keeps_source_unchanged(tmp_path):
    c, k, s, t, *_ = setup(tmp_path, ['No justified edit; keeping the weights unchanged.'])
    k.submission = None
    run_session(c, tmp_path / 'session', prompt=PROMPT, kernel=k, service=s, transport=t)
    assert endpoint(tmp_path)['endpoint_class'] == 'valid_unchanged'


def test_final_without_native_validation_is_rejected(tmp_path):
    c, k, s, t, *_ = setup(tmp_path, ['I am done.'])
    run_session(c, tmp_path / 'session', prompt=PROMPT, kernel=k, service=s, transport=t)
    assert endpoint(tmp_path)['endpoint_class'] == 'rejected'
    assert not (tmp_path / 'session/completion.json').exists()


def test_last_turn_is_declared_final_and_actions_there_are_not_executed(tmp_path):
    c, k, s, t, sent, *_ = setup(tmp_path, [ROLLOUT, ROLLOUT], turns=2)
    run_session(c, tmp_path / 'session', prompt=PROMPT, kernel=k, service=s, transport=t)
    assert sent[1]['input'][-1]['content'].endswith(FINAL_NOTICE)
    assert FINAL_NOTICE not in sent[0]['input'][-1]['content']
    assert endpoint(tmp_path)['endpoint_class'] == 'budget_stopped'
    assert len(list((tmp_path / 'requests').glob('turn_0002*'))) == 0


def test_tight_cap_switches_to_final_only_before_overspending(tmp_path):
    c, k, s, t, sent, _, ledger = setup(tmp_path, [ROLLOUT, 'Kept edit.'], cap=1.2)
    run_session(c, tmp_path / 'session', prompt=PROMPT, kernel=k, service=s, transport=t)
    state = ledger.state()
    assert state['calls'][0]['final_only'] is True
    assert sent[0]['input'][-1]['content'].endswith(FINAL_NOTICE)
    assert state['charged_usd'] <= 1.2
    assert endpoint(tmp_path)['endpoint_class'] == 'budget_stopped'


def test_send_failure_is_infrastructure_stop_with_reservation_retained(tmp_path):
    def broken(payload, timeout):
        raise TimeoutError('x')
    c, k, s, t, _, _, ledger = setup(tmp_path, [], send=broken)
    run_session(c, tmp_path / 'session', prompt=PROMPT, kernel=k, service=s, transport=t)
    assert endpoint(tmp_path)['endpoint_class'] == 'infrastructure_stopped'
    assert ledger.state()['charged_usd'] > 0


def test_contract_must_match_ledger_and_transport(tmp_path):
    c, k, s, t, *_ = setup(tmp_path, [])
    for change in (dict(session_cap_usd=9.0), dict(transport='openai_responses'), dict(feedback_byte_cap=1),
                   dict(status='prepared_disabled')):
        with pytest.raises((ValueError, PermissionError)):
            run_session({**c, **change}, tmp_path / 'never', prompt=PROMPT, kernel=k, service=s, transport=t)
    assert not (tmp_path / 'never').exists()


def test_invalid_forward_and_reserve_violation_are_refused_not_fatal(tmp_path):
    single = '```forward\n' + json.dumps(dict(kind='rollout', model='edited', case_ids=list(outcomes()))) + '\n```'
    c, k, s, t, sent, *_ = setup(tmp_path, ['```forward\n{"kind": "rollout"}\n```', single, ROLLOUT, 'Kept edit.'])
    c['reserved_final_practice_units'] = 5  # a 4-unit single-model rollout would leave only 4 of 8
    run_session(c, tmp_path / 'session', prompt=PROMPT, kernel=k, service=s, transport=t)
    first = json.loads(sent[1]['input'][-1]['content'])
    second = json.loads(sent[2]['input'][-1]['content'])
    assert first['executed'] is False and 'forward request fields' in first['error']
    assert second['executed'] is False and 'reserved' in second['error']
    assert endpoint(tmp_path)['endpoint_class'] == 'valid_edited'
    assert not (tmp_path / 'requests/turn_0001.json').exists() and not (tmp_path / 'requests/turn_0002.json').exists()


def test_reserve_must_fit_rollout_budget(tmp_path):
    c, k, s, t, *_ = setup(tmp_path, [])
    with pytest.raises(ValueError, match='reserved'):
        run_session({**c, 'reserved_final_practice_units': 9}, tmp_path / 'never', prompt=PROMPT, kernel=k,
                    service=s, transport=t)
