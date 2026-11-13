"""Bounded-request API accounting for the Paper 2 E/F pilot (P1 prerequisite).

The historical ``wsp_api.APIBudget`` reserves the full 1.05M-token context for
every request ($27.45 at the conservative rates), so it cannot admit a $10
session. This module replaces that reservation with a per-request upper bound
computed from the exact serialized request; ``wsp_api`` stays unchanged so
earlier receipts keep their meaning.

Input bound (text-only requests; any non-text user content is rejected):

    UTF-8 bytes of the instructions and of every user message
  + every prior output token replayed as history (reasoning and assistant text
    are re-billed at no more than their originally billed output tokens)
  + fixed per-request and per-item framing overhead

Each BPE text token covers at least one UTF-8 byte, so text cannot use more
tokens than its bytes. Replayed output is bounded by the provider's own earlier
usage counts rather than by its (much larger) encrypted serialization. Both are
accounting assumptions, so every settled response is checked against the
bound: if the provider reports more input tokens, the actual cost is debited
and the session stops. Replaying all 27 saved historical requests is recorded
in ``paper2_core_20261113/bound_validation.json``.

Rates are tiered as published on 2026-11-13: standard input is charged at the
cache-write rate (the highest standard input rate) and the long-context tier
(more than 272K input tokens: 2x input/cache, 1.5x output for the whole
request) applies whenever the bound cannot exclude it.

Charges are kept in one aggregate ledger shared by all sessions (file lock plus
atomic writes) and one sub-ledger per session. A reservation is debited before
dispatch and replaced by the actual cost only after a complete, audited
response. Anything ambiguous keeps the full reservation and locks that session;
other sessions continue under the aggregate cap. Nothing is retried.
"""
from __future__ import annotations

import contextlib
import fcntl
import json
import math
from pathlib import Path

from .wsp_api import MODEL, APIStop, post_response
from .wsp_api import audit_response as _audit_response_v1
from .wsp_io import atomic_json

FRAME_TOKENS_PER_REQUEST = 2048
FRAME_TOKENS_PER_ITEM = 64


def _finite_positive(value):
    return type(value) in (int, float) and math.isfinite(value) and value > 0


def input_token_bound(payload, prior_output_tokens):
    """Upper bound on billed input tokens for one text-only Responses request."""
    if type(prior_output_tokens) is not int or prior_output_tokens < 0:
        raise APIStop('prior output token count must be a known non-negative integer')
    items = payload.get('input')
    if not isinstance(items, list) or not items:
        raise APIStop('request history must be a non-empty list')
    text_bytes = len(payload.get('instructions', '').encode())
    for item in items:
        if item.get('role') == 'user':
            if not isinstance(item.get('content'), str):
                raise APIStop('only plain-text user content is admitted; images/files have no byte bound here')
            text_bytes += len(item['content'].encode())
        elif item.get('type') not in ('reasoning', 'message'):
            raise APIStop('unknown history item; no bound available')
    return text_bytes + prior_output_tokens + FRAME_TOKENS_PER_REQUEST + FRAME_TOKENS_PER_ITEM * len(items)


RATE_KEYS = {'standard_input_usd_per_million', 'standard_output_usd_per_million',
             'long_input_usd_per_million', 'long_output_usd_per_million', 'long_context_threshold_tokens'}

# Published 2026-11-13 (developers.openai.com/api/docs/models/gpt-6-astra): input $10, cache writes 1.25x,
# output $50; >272K input tokens: 2x input/cache and 1.5x output for the full request.
PUBLISHED_RATES_20261113 = dict(standard_input_usd_per_million=12.5, standard_output_usd_per_million=50.0,
    long_input_usd_per_million=25.0, long_output_usd_per_million=75.0, long_context_threshold_tokens=272_000)


def audit_response(response):
    """``wsp_api.audit_response`` plus one tolerance seen live on 2026-11-13: the model may repeat
    its final answer as several ``final_answer`` messages. Byte-identical repeats collapse to one;
    differing final answers still stop the session as ambiguous."""
    output = response.get('output')
    if isinstance(output, list):
        finals = [o for o in output if isinstance(o, dict) and o.get('type') == 'message'
                  and o.get('phase') == 'final_answer']
        if len(finals) > 1 and all(f.get('content') == finals[0].get('content') for f in finals):
            keep = id(finals[0])
            response = dict(response, output=[o for o in output if o not in finals or id(o) == keep])
    return _audit_response_v1(response)


def cost_usd(input_tokens, output_tokens, rates):
    tier = 'long' if input_tokens > rates['long_context_threshold_tokens'] else 'standard'
    return (input_tokens * rates[f'{tier}_input_usd_per_million']
            + output_tokens * rates[f'{tier}_output_usd_per_million']) / 1e6


class SharedLedger:
    """Aggregate and per-session accounting in one locked JSON file."""

    def __init__(self, directory, *, aggregate_cap_usd, rates, sessions, create=False, unstarted_floor_usd=0.0):
        """``sessions[name]`` has ``cap_usd`` (hard stop), ``max_calls`` and optional ``warn_usd`` (recorded
        warning only, never a stop). ``unstarted_floor_usd`` keeps that much of the aggregate available for
        every other declared session that has not yet made a call, so one session cannot starve the rest."""
        if not _finite_positive(aggregate_cap_usd):
            raise ValueError('finite positive aggregate cap required')
        if set(rates) != RATE_KEYS or not all(_finite_positive(v) for v in rates.values()):
            raise ValueError('explicit finite tiered input/output rates required')
        if not isinstance(sessions, dict) or not sessions:
            raise ValueError('declare every session and its cap up front')
        for name, spec in sessions.items():
            if (not isinstance(name, str) or not name or not {'cap_usd', 'max_calls'} <= set(spec)
                    or set(spec) - {'cap_usd', 'max_calls', 'warn_usd'}
                    or not _finite_positive(spec['cap_usd']) or type(spec['max_calls']) is not int
                    or not 1 <= spec['max_calls'] <= 48 or spec['cap_usd'] > aggregate_cap_usd + 1e-9
                    or ('warn_usd' in spec and not _finite_positive(spec['warn_usd']))):
                raise ValueError(f'invalid session declaration: {name!r}')
        if not (unstarted_floor_usd >= 0 and math.isfinite(unstarted_floor_usd)) or \
                unstarted_floor_usd * len(sessions) > aggregate_cap_usd + 1e-9:
            raise ValueError('invalid unstarted-session floor')
        if not unstarted_floor_usd and sum(s['cap_usd'] for s in sessions.values()) > aggregate_cap_usd + 1e-9:
            raise ValueError('session caps exceed the aggregate cap')
        self.directory = Path(directory)
        self.path = self.directory / 'ledger.json'
        self.lock_path = self.directory / 'ledger.lock'
        declared = dict(aggregate_cap_usd=aggregate_cap_usd, rates=rates, sessions=sessions)
        if unstarted_floor_usd:
            declared['unstarted_floor_usd'] = unstarted_floor_usd
        if create:
            self.directory.mkdir(parents=True, exist_ok=False, mode=0o700)
            self.lock_path.touch(mode=0o600)
            atomic_json(self.path, dict(declared=declared, charged_usd=0.0, calls=[],
                session_state={n: dict(charged_usd=0.0, calls=0, locked=False) for n in sessions},
                accounting='conservative upper bound at pinned rates; not an invoice'))
        else:
            state = json.loads(self.path.read_text())
            if state['declared'] != declared:
                raise ValueError('ledger declaration differs from the frozen contract')
        self.declared = declared

    @contextlib.contextmanager
    def _locked(self):
        with open(self.lock_path, 'r+') as handle:
            fcntl.flock(handle, fcntl.LOCK_EX)
            try:
                state = json.loads(self.path.read_text())
                yield state
                atomic_json(self.path, state)
            finally:
                fcntl.flock(handle, fcntl.LOCK_UN)

    def state(self):
        return json.loads(self.path.read_text())

    @staticmethod
    def _aggregate_room(state, session):
        floor = state['declared'].get('unstarted_floor_usd', 0.0)
        others = sum(1 for n, s in state['session_state'].items() if n != session and s['calls'] == 0)
        return state['declared']['aggregate_cap_usd'] - floor * others - state['charged_usd']

    @staticmethod
    def _warn(state, session):
        spec = state['declared']['sessions'][session]
        own = state['session_state'][session]
        if 'warn_usd' in spec and own['charged_usd'] > spec['warn_usd'] + 1e-12 and not own.get('warned'):
            own['warned'] = True
            state.setdefault('warnings', []).append(dict(session=session, warn_usd=spec['warn_usd'],
                charged_usd=own['charged_usd'], after_call=own['calls'], effect='warning only; not a stop'))

    def would_admit(self, session, *, reservation_usd, final_reserve_usd, final_only):
        """Read-only admission check used by drivers to decide on a final-only turn."""
        state = self.state()
        spec = state['declared']['sessions'][session]
        own = state['session_state'][session]
        headroom = 0.0 if final_only else final_reserve_usd
        return (not own['locked'] and own['calls'] < spec['max_calls']
                and own['charged_usd'] + reservation_usd + headroom <= spec['cap_usd'] + 1e-12
                and reservation_usd <= self._aggregate_room(state, session) + 1e-12)

    def admit(self, session, *, reservation_usd, final_reserve_usd, final_only, request):
        """Debit a reservation before dispatch, or raise without dispatching."""
        if not _finite_positive(reservation_usd) or not (final_reserve_usd >= 0 and math.isfinite(final_reserve_usd)):
            raise APIStop('invalid reservation')
        with self._locked() as state:
            spec = state['declared']['sessions'].get(session)
            if spec is None:
                raise APIStop('undeclared session')
            own = state['session_state'][session]
            headroom = 0.0 if final_only else final_reserve_usd
            if own['locked']:
                raise APIStop('session locked by an earlier ambiguous or stopped call; no retry')
            if own['calls'] >= spec['max_calls']:
                raise APIStop('session call budget exhausted')
            if own['charged_usd'] + reservation_usd + headroom > spec['cap_usd'] + 1e-12:
                raise APIStop('session cap would not cover this call plus the final-response reserve')
            if reservation_usd > self._aggregate_room(state, session) + 1e-12:
                raise APIStop('aggregate cap (less the floor kept for unstarted sessions) reached')
            own['calls'] += 1
            own['charged_usd'] += reservation_usd
            own['locked'] = True  # cleared only by a complete, audited settlement
            state['charged_usd'] += reservation_usd
            call_id = f'{session}/call_{own["calls"]:04d}'
            state['calls'].append(dict(id=call_id, status='reserved', reservation_usd=reservation_usd,
                final_only=final_only, input_token_bound=request['input_token_bound'],
                max_output_tokens=request['max_output_tokens']))
        return call_id

    def settle(self, call_id, *, actual_usd, within_bound):
        session = call_id.split('/')[0]
        with self._locked() as state:
            row = next(r for r in state['calls'] if r['id'] == call_id)
            if row['status'] != 'reserved':
                raise APIStop('call already settled')
            own = state['session_state'][session]
            # Never refund below the actual cost; an exceeded bound is debited in full and stops the session.
            delta = actual_usd - row['reservation_usd']
            own['charged_usd'] += delta
            state['charged_usd'] += delta
            row.update(status='settled' if within_bound else 'settled_bound_exceeded', actual_usd=actual_usd)
            own['locked'] = not within_bound
            self._warn(state, session)  # on settled (actual) spend, not on the conservative reservation

    def mark_ambiguous(self, call_id):
        with self._locked() as state:
            row = next(r for r in state['calls'] if r['id'] == call_id)
            row['status'] = 'ambiguous_reservation_retained'


class BoundedResponsesTransport:
    """Drop-in for ``wsp_api.ResponsesTransport`` with bounded, shared admission."""

    def __init__(self, ledger, session, *, max_output_tokens, max_initial_prompt_bytes, max_feedback_bytes,
                 receipts, timeout=900, send=post_response):
        if type(max_output_tokens) is not int or not 1 <= max_output_tokens <= 128000:
            raise ValueError('bounded output cap required')
        if any(type(v) is not int or v < 1 for v in (max_initial_prompt_bytes, max_feedback_bytes)):
            raise ValueError('bounded initial-prompt and feedback sizes (UTF-8 bytes) required')
        self.ledger = ledger
        self.session = session
        self.max_output = max_output_tokens
        self.max_initial_prompt_bytes = max_initial_prompt_bytes
        self.max_feedback_bytes = max_feedback_bytes
        self.receipts = Path(receipts)
        self.receipts.mkdir(parents=True, exist_ok=False, mode=0o700)
        self.timeout = timeout
        self.send = send
        self.history = []
        self.last_id = None
        self.prior_output_tokens = 0
        self.rates = ledger.declared['rates']

    def _payload(self, history):
        return dict(model=MODEL, instructions="Answer the user's request.", input=history, store=False,
            reasoning=dict(effort='max', context='all_turns'), tools=[], tool_choice='none',
            service_tier='default', max_output_tokens=self.max_output, truncation='disabled')

    def plan(self, prompt):
        """Bounds and reservations for the next call without dispatching it."""
        cap = self.max_feedback_bytes if self.history else self.max_initial_prompt_bytes
        if len(prompt.encode()) > cap:
            raise APIStop('prompt/feedback exceeds the frozen byte cap')
        payload = self._payload(self.history + [dict(role='user', content=prompt)])
        bound = input_token_bound(payload, self.prior_output_tokens)
        reservation = cost_usd(bound, self.max_output, self.rates)
        # A later final turn carries this call's output plus one more capped feedback message.
        final_bound = bound + self.max_output + self.max_feedback_bytes + FRAME_TOKENS_PER_ITEM * 3
        return dict(payload=payload, input_token_bound=bound, reservation_usd=reservation,
                    final_reserve_usd=cost_usd(final_bound, self.max_output, self.rates))

    def complete(self, prompt, thread_id=None, *, final_only=False):
        if thread_id != self.last_id:
            raise APIStop('API conversation identity changed')
        plan = self.plan(prompt)
        call_id = self.ledger.admit(self.session, reservation_usd=plan['reservation_usd'],
            final_reserve_usd=plan['final_reserve_usd'], final_only=final_only,
            request=dict(input_token_bound=plan['input_token_bound'], max_output_tokens=self.max_output))
        directory = self.receipts / call_id.split('/')[1]
        directory.mkdir(mode=0o700)
        atomic_json(directory / 'request.json', dict(payload=plan['payload'],
            input_token_bound=plan['input_token_bound'], reservation_usd=plan['reservation_usd'],
            final_reserve_usd=plan['final_reserve_usd'], final_only=final_only))
        try:
            response = self.send(plan['payload'], self.timeout)
            atomic_json(directory / 'response.json', response)
            audit = audit_response(response)
            usage = response['usage']
        except BaseException as exc:
            self.ledger.mark_ambiguous(call_id)
            # Never serialize SDK/HTTP exception strings: they can contain secrets.
            atomic_json(directory / 'failure.json', dict(status='stopped_no_retry', error_type=type(exc).__name__))
            raise APIStop('API request failed or response invalid; reservation retained; no retry') from None
        within = usage['input_tokens'] <= plan['input_token_bound'] and usage['output_tokens'] <= self.max_output
        self.ledger.settle(call_id, actual_usd=cost_usd(usage['input_tokens'], usage['output_tokens'], self.rates),
                           within_bound=within)
        if not within:
            atomic_json(directory / 'failure.json', dict(status='bound_exceeded_session_stopped',
                input_tokens=usage['input_tokens'], input_token_bound=plan['input_token_bound']))
            raise APIStop('provider usage exceeded the declared bound; actual cost debited; session stopped')
        self.history = plan['payload']['input'] + response['output']
        self.prior_output_tokens += usage['output_tokens']
        self.last_id = response['id']
        return dict(response=response, audit=audit, returncode=0, transport='openai_responses_bounded',
                    call_id=call_id, input_token_bound=plan['input_token_bound'])
