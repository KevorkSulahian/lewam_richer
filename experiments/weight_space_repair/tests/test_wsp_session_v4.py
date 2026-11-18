import hashlib
import json

import torch

from weight_space_repair.checkpoints import sha256_file
from weight_space_repair.wsp_api_bounded import PUBLISHED_RATES_20261113, BoundedResponsesTransport, SharedLedger
from weight_space_repair.wsp_service import ForwardService
from weight_space_repair.wsp_session_v4 import run_session
from weight_space_repair.wsp_store import PatchLimits, WeightStore, patch_identity

PROMPT = 'Synthetic grasp task; no real dispatch'
G = dict(lifted=True, close_distance_cm=1.5, min_handle_distance_cm=0.9)


def outcomes(ids, pattern):
    return {c: {label: dict(native_success=s, steps=100, trace_sha256=str(i) * 64, trace_result_array=f'{c}_{label}.npz',
                            **G) for label, s in [('original', a), ('edited', b)]}
            for i, (c, (a, b)) in enumerate(zip(ids, pattern))}


PRACTICE = [f'case_{i}' for i in range(4)]
HELD = [f'H{i}' for i in range(16)]


def setup(tmp_path, replies, *, turns=6, edited=True, checks=2):
    checkpoint = tmp_path / 'base.pt'
    torch.save({'bias': torch.zeros(7)}, checkpoint)
    store = WeightStore(checkpoint, expected_sha256=sha256_file(checkpoint), editable=['bias'],
                        limits=PatchLimits(7, 1., 5., 10.))
    if edited:
        store.save_edit('bias', torch.tensor([0.5, 0, 0, 0, 0, 0, 0.]))
    patch = tmp_path / 'patch'
    store.export(patch)
    identity = patch_identity(patch)
    practice = outcomes(PRACTICE, [(False, True), (True, False), (False, False), (False, True)])
    seen = []

    def held_backend(request):
        seen.append(request['case_ids'])
        return outcomes(request['case_ids'], [(False, True)] * len(request['case_ids']))
    service = ForwardService(tmp_path / 'requests', execution_enabled=True,
        case_catalog={k: dict(partition='practice', kind='rollout') for k in PRACTICE},
        budgets=dict(snapshot=0, rollout=8), backend=lambda r: practice, candidate_identity=lambda: identity)
    heldout = ForwardService(tmp_path / 'held', execution_enabled=True,
        case_catalog={k: dict(partition='practice', kind='rollout') for k in HELD},
        budgets=dict(snapshot=0, rollout=32), backend=held_backend, candidate_identity=lambda: identity)
    sent = []

    def send(payload, timeout):
        sent.append(payload)
        return dict(status='completed', model='gpt-6-astra', id=f'resp_{len(sent)}',
                    usage=dict(input_tokens=100, output_tokens=50),
                    output=[dict(type='message', role='assistant', phase='final_answer',
                                 content=[dict(type='output_text', text=replies[len(sent) - 1])])])
    ledger = SharedLedger(tmp_path / 'ledger', aggregate_cap_usd=10.0, rates=PUBLISHED_RATES_20261113,
                          sessions=dict(G1=dict(cap_usd=10.0, max_calls=24)), create=True)
    transport = BoundedResponsesTransport(ledger, 'G1', max_output_tokens=16000, max_initial_prompt_bytes=80000,
                                          max_feedback_bytes=12000, receipts=tmp_path / 'receipts', send=send)
    contract = dict(feedback_protocol='complete_outcomes_grasp_v1', status='authorized_frozen', execution_enabled=True,
        transport='openai_responses_bounded', session_id='G1', session_cap_usd=10.0, max_llm_turns=turns,
        minimum_native_validation_episodes=4, feedback_byte_cap=12000, reserved_final_practice_units=4,
        heldout_checks=checks, heldout_block=8, prompt_sha256=hashlib.sha256(PROMPT.encode()).hexdigest())
    kernel = type('K', (), dict(submission=patch, run=lambda self, code: dict(ok=True, executed=True)))()
    return contract, kernel, service, heldout, transport, sent, seen


ROLLOUT = '```forward\n' + json.dumps(dict(kind='rollout', model='both', case_ids=PRACTICE)) + '\n```'
CHECK = '```forward\n{"kind": "heldout_check"}\n```'


def run(tmp_path, replies, **kw):
    c, k, s, h, t, sent, seen = setup(tmp_path, replies, **kw)
    run_session(c, tmp_path / 'session', prompt=PROMPT, kernel=k, service=s, heldout=h, heldout_ids=HELD, transport=t)
    return json.loads((tmp_path / 'session/endpoint.json').read_text()), sent, seen


def test_practice_and_heldout_then_valid_edited(tmp_path):
    ep, sent, seen = run(tmp_path, [ROLLOUT, CHECK, 'Kept the edit.'])
    assert ep['endpoint_class'] == 'valid_edited'
    practice = json.loads(sent[1]['input'][-1]['content'])
    assert practice['paired_summary']['repairs'] == 2 and practice['paired_summary']['edited_lifted'] == 4
    assert practice['outcomes'][0]['models']['edited']['close_distance_cm'] == 1.5
    held = json.loads(sent[2]['input'][-1]['content'])
    assert held['status'] == 'heldout_check_complete' and held['paired_summary']['cases'] == 8
    assert seen == [HELD[:8]] and 'H0' not in sent[2]['input'][-1]['content']


def test_edit_without_heldout_check_is_rejected(tmp_path):
    ep, *_ = run(tmp_path, [ROLLOUT, 'Kept the edit.'])
    assert ep['endpoint_class'] == 'rejected' and 'held-out checks 0' in ep['reason']


def test_heldout_checks_are_limited_and_sequential(tmp_path):
    ep, sent, seen = run(tmp_path, [CHECK, CHECK, CHECK, ROLLOUT, 'Done.'], turns=6, checks=2)
    assert seen == [HELD[:8], HELD[8:16]]
    assert 'all 2 held-out checks used' in sent[3]['input'][-1]['content']
    assert ep['endpoint_class'] == 'valid_edited'


def test_heldout_check_rejects_chosen_starts(tmp_path):
    body = '```forward\n{"kind": "heldout_check", "case_ids": ["H5"]}\n```'
    ep, sent, seen = run(tmp_path, [body, 'Unchanged? no: kept.'])
    assert seen == [] and 'takes no other fields' in sent[1]['input'][-1]['content']


def test_revert_on_final_turn_submits_unchanged(tmp_path):
    ep, sent, _ = run(tmp_path, [ROLLOUT, CHECK, 'The held-out check was worse.\nREVERT'], turns=3)
    assert ep['endpoint_class'] == 'valid_unchanged' and ep['reverted'] is True
    assert 'REVERT' in sent[2]['input'][-1]['content']  # the final notice offers it


def test_unchanged_without_edit(tmp_path):
    ep, *_ = run(tmp_path, ['No edit.'], edited=False)
    assert ep['endpoint_class'] == 'valid_unchanged' and ep['reverted'] is False
