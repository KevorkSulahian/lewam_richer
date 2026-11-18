"""Version 4 session driver for the Paper 2 grasp sessions (G). ``wsp_session_v3`` stays unchanged.

Differences from v3 (each follows from a pilot finding):
* rollout feedback is ``complete_outcomes_grasp_v1``: every outcome also reports lifted / close distance / minimum
  handle distance (wsp_grasp), and the mandatory part carries them;
* a harness-chosen HELD-OUT CHECK: ```forward {"kind": "heldout_check"}``` runs the current edit and the unedited
  weights, paired, on the next fixed block of held-out starts the editor cannot choose or inspect; limited to
  ``heldout_checks`` uses; it does not draw on the practice budgets;
* acceptance: an edit is submitted only if this exact edit has a paired practice validation on at least
  ``minimum_native_validation_episodes`` states AND at least one held-out check;
* REVERT: a final reply (including on the final-only turn) whose text has a line that is exactly ``REVERT`` submits
  the unedited weights; nothing else is executed on the final turn.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

from .checkpoints import sha256_file
from .wsp_api import APIStop
from .wsp_api_bounded import BoundedResponsesTransport
from .wsp_grasp import render_grasp_rollout_feedback, render_heldout_feedback
from .wsp_io import atomic_json
from .wsp_session_v2 import parse_action
from .wsp_session_v3 import _admit_forward, _endpoint, _validated_episodes
from .wsp_store import patch_identity

FINAL_NOTICE = ('\n\nFINAL TURN. The API budget admits no further feedback turns. Reply now WITHOUT a fenced '
                'block: state what you changed (or that you keep the weights unchanged) and the evidence. The '
                'currently saved edit is submitted if it passed the acceptance checks; to submit the unedited '
                'weights instead, include a line containing only REVERT. Nothing else will be executed.')


def _heldout_done(heldout, current):
    done = [json.loads(p.read_text()) for p in Path(heldout.directory).glob('*.json')]
    return sum(1 for r in done if r.get('status') == 'complete' and r.get('candidate_sha256') == current)


def _submit(output, *, index, thread, kernel, service, heldout, minimum, reverted):
    if reverted or kernel.submission is None or not json.loads(
            (Path(kernel.submission) / 'manifest.json').read_text())['stats']['changed_parameters']:
        atomic_json(Path(output) / 'completion.json', dict(status='submitted_unchanged', turns=index, thread_id=thread,
            changed_parameters=0, reverted=bool(reverted),
            interpretation='editor submitted the source weights unchanged' + (' (REVERT)' if reverted else '')))
        return _endpoint(output, 'valid_unchanged', turns=index, changed_parameters=0, reverted=bool(reverted))
    current = patch_identity(kernel.submission)
    episodes = _validated_episodes(service, current)
    checks = _heldout_done(heldout, current)
    if episodes < minimum or checks < 1:
        return _endpoint(output, 'rejected', turns=index, candidate_sha256=current,
                         reason=f'paired practice validation {episodes} (need {minimum}); held-out checks {checks} (need 1)')
    manifest = json.loads((Path(kernel.submission) / 'manifest.json').read_text())
    atomic_json(Path(output) / 'completion.json', dict(status='submitted', turns=index, thread_id=thread,
        patch=str(kernel.submission), patch_manifest_sha256=sha256_file(Path(kernel.submission) / 'manifest.json'),
        candidate_sha256=current, changed_parameters=manifest['stats']['changed_parameters'],
        edited_policy_validation_episodes=episodes, heldout_checks=checks,
        interpretation='submission recorded; independent task-success evaluation still required'))
    return _endpoint(output, 'valid_edited', turns=index, candidate_sha256=current,
                     changed_parameters=manifest['stats']['changed_parameters'])


def _is_revert(text):
    return any(line.strip() == 'REVERT' for line in text.splitlines())


def run_session(contract, output, *, prompt, kernel, service, heldout, heldout_ids, transport):
    if contract.get('feedback_protocol') != 'complete_outcomes_grasp_v1':
        raise PermissionError('complete_outcomes_grasp_v1 feedback required')
    if contract.get('execution_enabled') is not True or contract.get('status') != 'authorized_frozen':
        raise PermissionError('a separately frozen execution contract is required')
    if contract.get('transport') != 'openai_responses_bounded' or not isinstance(transport, BoundedResponsesTransport):
        raise ValueError('v4 requires the bounded API transport')
    declared = transport.ledger.declared['sessions'][transport.session]
    if contract.get('session_cap_usd') != declared['cap_usd'] or contract.get('session_id') != transport.session:
        raise ValueError('contract session/cap differ from the shared ledger declaration')
    if contract.get('prompt_sha256') != hashlib.sha256(prompt.encode()).hexdigest():
        raise ValueError('prompt not bound to execution contract')
    turns, minimum = contract.get('max_llm_turns'), contract.get('minimum_native_validation_episodes')
    checks_allowed, block = contract.get('heldout_checks'), contract.get('heldout_block')
    if any(type(v) is not int or v < 1 for v in (turns, minimum, checks_allowed, block)):
        raise ValueError('explicit positive turn, validation and held-out budgets required')
    if len(heldout_ids) < checks_allowed * block or len(set(heldout_ids)) != len(heldout_ids):
        raise ValueError('not enough distinct held-out starts for the declared checks')
    if contract.get('feedback_byte_cap') != transport.max_feedback_bytes:
        raise ValueError('feedback cap differs from transport')
    reserved = contract.get('reserved_final_practice_units')
    if type(reserved) is not int or not 0 <= reserved <= service.budgets.get('rollout', -1):
        raise ValueError('explicit reserved final-validation units within the rollout budget required')
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    atomic_json(output / 'intent.json', dict(contract, heldout_ids_sha256=hashlib.sha256(
        json.dumps(heldout_ids).encode()).hexdigest()))
    thread, message = None, prompt
    for index in range(1, turns + 1):
        directory = output / f'turn_{index:04d}'
        directory.mkdir()
        try:
            plan = transport.plan(message)
        except APIStop as exc:
            return _endpoint(output, 'infrastructure_stopped', turns=index - 1, reason=str(exc))
        final_only = index == turns or not transport.ledger.would_admit(transport.session,
            reservation_usd=plan['reservation_usd'], final_reserve_usd=plan['final_reserve_usd'], final_only=False)
        if final_only:
            try:
                final_plan = transport.plan(message + FINAL_NOTICE)
            except APIStop as exc:
                return _endpoint(output, 'infrastructure_stopped', turns=index - 1, reason=str(exc))
            if not transport.ledger.would_admit(transport.session, reservation_usd=final_plan['reservation_usd'],
                                                final_reserve_usd=0.0, final_only=True):
                return _endpoint(output, 'budget_stopped', turns=index - 1, reason='no admissible final turn')
            message = message + FINAL_NOTICE
        (directory / 'prompt.txt').write_text(message)
        atomic_json(directory / 'intent.json', dict(status='dispatched', thread_id=thread, final_only=final_only,
            prompt_sha256=sha256_file(directory / 'prompt.txt')))
        try:
            raw = transport.complete(message, thread, final_only=final_only)
        except APIStop as exc:
            atomic_json(directory / 'failure.json', dict(status='stopped_no_retry', error=str(exc)))
            return _endpoint(output, 'infrastructure_stopped', turns=index, reason=str(exc))
        audit = raw['audit']
        thread = audit['thread_id']
        atomic_json(directory / 'raw.json', raw)
        (directory / 'reply.txt').write_text(audit['text'])
        try:
            kind, body = parse_action(audit['text'])
        except ValueError as exc:
            if final_only and _is_revert(audit['text']):
                kind, body = 'final', audit['text']
            else:
                atomic_json(directory / 'failure.json', dict(status='protocol_violation', error=str(exc)))
                return _endpoint(output, 'rejected', turns=index, reason=f'unparseable reply: {exc}')
        if kind == 'final':
            return _submit(output, index=index, thread=thread, kernel=kernel, service=service, heldout=heldout,
                           minimum=minimum, reverted=_is_revert(body))
        if final_only:
            atomic_json(directory / 'failure.json', dict(status='action_on_final_turn_not_executed'))
            return _endpoint(output, 'budget_stopped', turns=index, reason='action requested on the final-only turn')
        cap = transport.max_feedback_bytes - len(FINAL_NOTICE.encode())
        try:
            if kind == 'python':
                result = kernel.run(body)
                message = json.dumps(result, sort_keys=True, allow_nan=False)
                if len(message.encode()) > cap:
                    excerpt = message.encode()[:cap - 400].decode(errors='ignore')
                    message = json.dumps(dict(status='output_truncated', excerpt=excerpt,
                        note='Non-rollout detail truncated; inspect permitted saved arrays.'))
                atomic_json(directory / 'result.json', result)
                continue
            try:
                parsed = json.loads(body)
            except json.JSONDecodeError:
                parsed = None
            if isinstance(parsed, dict) and parsed.get('kind') == 'heldout_check':
                used = len(list(Path(heldout.directory).glob('*.json')))
                candidate = patch_identity(kernel.submission) if kernel.submission else None
                if set(parsed) != {'kind'}:
                    message = json.dumps(dict(ok=False, executed=False,
                        error='heldout_check takes no other fields; the harness chooses the starts'))
                elif used >= checks_allowed:
                    message = json.dumps(dict(ok=False, executed=False, error=f'all {checks_allowed} held-out checks used'))
                elif candidate is None:
                    message = json.dumps(dict(ok=False, executed=False, error='no saved edit to check'))
                else:
                    ids = heldout_ids[used * block:(used + 1) * block]
                    request = dict(kind='rollout', model='both', case_ids=ids)
                    result = heldout.dispatch(f'heldout_{used:02d}', request)
                    message = render_heldout_feedback(used, ids, result, candidate_sha256=candidate)
                    atomic_json(directory / 'heldout_feedback.json', json.loads(message))
                atomic_json(directory / 'result.json', dict(heldout=True, message=json.loads(message)))
                continue
            request_id = f'turn_{index:04d}'
            request, refusal = _admit_forward(body, service, reserved)
            if refusal is None:
                try:
                    result = service.dispatch(request_id, request)
                except (ValueError, PermissionError) as exc:
                    if (Path(service.directory) / f'{request_id}.json').exists():
                        raise
                    refusal = f'{type(exc).__name__}: {exc}'
            if refusal is not None:
                result = dict(ok=False, executed=False, error=f'forward request refused before dispatch: {refusal}')
                atomic_json(directory / 'refusal.json', dict(body=body, **result))
                atomic_json(directory / 'result.json', result)
                message = json.dumps(result, sort_keys=True)
                continue
            atomic_json(directory / 'result.json', result)
            if request['kind'] == 'rollout':
                receipt = json.loads((Path(service.directory) / f'{request_id}.json').read_text())
                if receipt['status'] != 'complete' or receipt['request'] != request or receipt['result'] != result:
                    raise ValueError('completed forward receipt does not bind feedback')
                message = render_grasp_rollout_feedback(request, result, candidate_sha256=receipt['candidate_sha256'],
                                                        maximum_characters=cap)
                atomic_json(directory / 'feedback_delivery.json', dict(protocol='complete_outcomes_grasp_v1',
                    bytes=len(message.encode()), candidate_sha256=receipt['candidate_sha256'],
                    case_ids=request['case_ids'], message_sha256=hashlib.sha256(message.encode()).hexdigest()))
            else:
                message = json.dumps(result, sort_keys=True, allow_nan=False)
                if len(message.encode()) > cap:
                    excerpt = message.encode()[:cap - 400].decode(errors='ignore')
                    message = json.dumps(dict(status='output_truncated', excerpt=excerpt,
                        note='Non-rollout detail truncated; inspect permitted saved arrays.'))
        except Exception as exc:
            atomic_json(directory / 'failure.json', dict(status='stopped_no_retry', error=f'{type(exc).__name__}: {exc}'))
            return _endpoint(output, 'infrastructure_stopped', turns=index, reason=f'{type(exc).__name__}: {exc}')
    return _endpoint(output, 'budget_stopped', turns=turns, reason='turn budget exhausted')
