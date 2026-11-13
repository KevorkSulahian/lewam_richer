"""Version 3 repair-session driver for the Paper 2 E/F pilot (bounded API accounting).

Differences from ``wsp_session_v2`` (which stays unchanged for historical runs):

* only ``wsp_api_bounded.BoundedResponsesTransport`` is accepted, and the contract's
  session cap must equal the shared ledger's declared cap for that session;
* when the ledger cannot admit an ordinary turn plus the final-response reserve, or
  the turn budget reaches its last turn, the driver appends ``FINAL_NOTICE`` and
  dispatches exactly one declared final-only turn; nothing is executed after it;
* every exit writes ``endpoint.json`` with one of the protocol's endpoint classes:
  valid_edited, valid_unchanged, rejected, infrastructure_stopped, budget_stopped.

Feedback is always ``complete_outcomes_v1`` and is capped in UTF-8 bytes.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

from .checkpoints import sha256_file
from .feedback_delivery import render_rollout_feedback
from .wsp_api import APIStop
from .wsp_api_bounded import BoundedResponsesTransport
from .wsp_io import atomic_json
from .wsp_session_v2 import parse_action
from .wsp_store import patch_identity

FINAL_NOTICE = ('\n\nFINAL TURN. The API budget admits no further feedback turns. Reply now WITHOUT a fenced '
                'block: state what you changed (or that you keep the weights unchanged) and the evidence. The '
                'currently saved, natively validated edit (if any) is submitted; nothing else will be executed.')


def _endpoint(output, kind, **detail):
    atomic_json(Path(output) / 'endpoint.json', dict(endpoint_class=kind, **detail))
    return kind


def _validated_episodes(service, current):
    completed = [json.loads(p.read_text()) for p in Path(service.directory).glob('*.json')]
    return len({case for r in completed
                if r.get('status') == 'complete' and r.get('kind') == 'rollout'
                and r.get('candidate_sha256') == current and r['request']['model'] == 'both'
                for case in r['request']['case_ids']})


def _admit_forward(body, service, reserved):
    """Parse a forward block and protect the final-validation reserve; refusals are fed back, not executed."""
    try:
        request = json.loads(body)
    except json.JSONDecodeError as exc:
        return None, f'invalid JSON: {exc}'
    if not isinstance(request, dict):
        return None, 'forward block must be a JSON object'
    if request.get('kind') == 'rollout' and request.get('model') != 'both' and isinstance(request.get('case_ids'), list):
        spent = sum(r['units'] for p in Path(service.directory).glob('*.json')
                    if (r := json.loads(p.read_text())).get('kind') == 'rollout')
        cost = len(request['case_ids'])
        if service.budgets['rollout'] - spent - cost < reserved:
            return None, (f'{reserved} rollout units are reserved for paired (model=both) validation of the '
                          'submitted candidate')
    return request, None


def _submit(output, *, index, thread, kernel, service, minimum):
    if kernel.submission is None or not json.loads((Path(kernel.submission) / 'manifest.json').read_text())[
            'stats']['changed_parameters']:
        # Keeping the source unchanged is an allowed answer and needs no candidate validation.
        atomic_json(Path(output) / 'completion.json', dict(status='submitted_unchanged', turns=index, thread_id=thread,
            changed_parameters=0, interpretation='editor kept the source weights unchanged'))
        return _endpoint(output, 'valid_unchanged', turns=index, changed_parameters=0)
    current = patch_identity(kernel.submission)
    episodes = _validated_episodes(service, current)
    if episodes < minimum:
        return _endpoint(output, 'rejected', turns=index, candidate_sha256=current,
                         reason=f'paired native validation {episodes} < required {minimum}')
    manifest = json.loads((Path(kernel.submission) / 'manifest.json').read_text())
    changed = manifest['stats']['changed_parameters']
    atomic_json(Path(output) / 'completion.json', dict(status='submitted', turns=index, thread_id=thread,
        patch=str(kernel.submission), patch_manifest_sha256=sha256_file(Path(kernel.submission) / 'manifest.json'),
        candidate_sha256=current, changed_parameters=changed, edited_policy_validation_episodes=episodes,
        interpretation='submission recorded; independent task-success evaluation still required'))
    return _endpoint(output, 'valid_edited', turns=index,
                     candidate_sha256=current, changed_parameters=changed)


def run_session(contract, output, *, prompt, kernel, service, transport):
    if contract.get('feedback_protocol') != 'complete_outcomes_v1':
        raise PermissionError('complete_outcomes_v1 feedback required')
    if contract.get('execution_enabled') is not True or contract.get('status') != 'authorized_frozen':
        raise PermissionError('setup only; a separately frozen execution contract is required')
    if contract.get('transport') != 'openai_responses_bounded' or not isinstance(transport, BoundedResponsesTransport):
        raise ValueError('v3 requires the bounded API transport and an explicit bounded contract')
    declared = transport.ledger.declared['sessions'][transport.session]
    if contract.get('session_cap_usd') != declared['cap_usd'] or contract.get('session_id') != transport.session:
        raise ValueError('contract session/cap differ from the shared ledger declaration')
    if contract.get('prompt_sha256') != hashlib.sha256(prompt.encode()).hexdigest():
        raise ValueError('prompt not bound to execution contract')
    turns, minimum = contract.get('max_llm_turns'), contract.get('minimum_native_validation_episodes')
    if type(turns) is not int or turns < 1 or type(minimum) is not int or minimum < 1:
        raise ValueError('explicit positive turn budget and native validation minimum required')
    if contract.get('feedback_byte_cap') != transport.max_feedback_bytes:
        raise ValueError('feedback cap differs from transport')
    reserved = contract.get('reserved_final_practice_units')
    if type(reserved) is not int or not 0 <= reserved <= service.budgets.get('rollout', -1):
        raise ValueError('explicit reserved final-validation units within the rollout budget required')
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    atomic_json(output / 'intent.json', contract)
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
            atomic_json(directory / 'failure.json', dict(status='protocol_violation', error=str(exc)))
            return _endpoint(output, 'rejected', turns=index, reason=f'unparseable reply: {exc}')
        if kind == 'final':
            return _submit(output, index=index, thread=thread, kernel=kernel, service=service, minimum=minimum)
        if final_only:
            atomic_json(directory / 'failure.json', dict(status='action_on_final_turn_not_executed'))
            return _endpoint(output, 'budget_stopped', turns=index, reason='action requested on the final-only turn')
        try:
            if kind == 'python':
                result = kernel.run(body)
            else:
                request_id = f'turn_{index:04d}'
                request, refusal = _admit_forward(body, service, reserved)
                if refusal is None:
                    try:
                        result = service.dispatch(request_id, request)
                    except (ValueError, PermissionError) as exc:
                        if (Path(service.directory) / f'{request_id}.json').exists():
                            raise  # dispatched then failed: infrastructure, never refunded
                        refusal = f'{type(exc).__name__}: {exc}'
                if refusal is not None:
                    request = None
                    result = dict(ok=False, executed=False, error=f'forward request refused before dispatch: {refusal}')
                    atomic_json(directory / 'refusal.json', dict(body=body, **result))
            atomic_json(directory / 'result.json', result)
            cap = transport.max_feedback_bytes - len(FINAL_NOTICE.encode())  # room for a later final notice
            if (kind == 'forward' and request is not None and request['kind'] == 'rollout'
                    and result.get('inference_dispatched') is not False):
                receipt = json.loads((Path(service.directory) / f'{request_id}.json').read_text())
                if receipt['status'] != 'complete' or receipt['request'] != request or receipt['result'] != result:
                    raise ValueError('completed forward receipt does not bind feedback')
                message = render_rollout_feedback(request, result, candidate_sha256=receipt['candidate_sha256'],
                                                  maximum_characters=cap)
                if len(message.encode()) > cap:
                    raise ValueError('complete outcome feedback exceeds the byte cap; stop rather than truncate')
                atomic_json(directory / 'feedback_delivery.json', dict(protocol='complete_outcomes_v1',
                    bytes=len(message.encode()), candidate_sha256=receipt['candidate_sha256'],
                    case_ids=request['case_ids'], message_sha256=hashlib.sha256(message.encode()).hexdigest()))
            else:
                message = json.dumps(result, sort_keys=True, allow_nan=False)
                if len(message.encode()) > cap:
                    excerpt = message.encode()[:cap - 400].decode(errors='ignore')
                    message = json.dumps(dict(status='output_truncated', excerpt=excerpt,
                        note='Non-rollout detail truncated; inspect permitted saved arrays. '
                             'Native outcome summaries are never truncated.'))
        except Exception as exc:
            atomic_json(directory / 'failure.json', dict(status='stopped_no_retry', error=f'{type(exc).__name__}: {exc}'))
            return _endpoint(output, 'infrastructure_stopped', turns=index, reason=f'{type(exc).__name__}: {exc}')
    return _endpoint(output, 'budget_stopped', turns=turns, reason='turn budget exhausted')
