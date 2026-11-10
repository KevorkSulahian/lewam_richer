"""Responses transport with durable reservations; no retries or model fallback.

Standard-tier upper accounting rates include long-context/cache-write premiums.
These are conservative guards, not invoices. Only fresh runs are supported.
"""
from __future__ import annotations

import json
import math
import os
from pathlib import Path
import urllib.request

from .wsp_io import atomic_json

MODEL = 'gpt-6-astra'
CONTEXT = 1_050_000
INPUT_RATE = 25.0  # $/M: long-context cache writes, highest standard input rate
OUTPUT_RATE = 75.0  # $/M: long-context output


class APIStop(RuntimeError):
    pass


def audit_response(response):
    if (response.get('status') != 'completed' or response.get('model') != MODEL
            or not isinstance(response.get('id'), str) or not response['id'].startswith('resp_')
            or response.get('error')):
        raise APIStop('API incomplete response or model mismatch; no retry')
    texts = []
    messages = []
    for item in response.get('output', []):
        if item.get('type') == 'reasoning':
            continue
        if item.get('type') != 'message' or item.get('role') != 'assistant':
            raise APIStop('API unexpected tool/output item; no retry')
        if item.get('phase') not in (None, 'commentary', 'final_answer'):
            raise APIStop('API unknown message phase; no retry')
        messages.append(item)
        for part in item.get('content', []):
            if part.get('type') != 'output_text':
                raise APIStop('API refusal or unexpected content; no retry')
    final = [item for item in messages if item.get('phase') == 'final_answer']
    if len(final) == 1 and all(item.get('phase') is not None for item in messages):
        selected = final[0]
    elif len(messages) == 1 and messages[0].get('phase') is None:
        selected = messages[0]
    else:
        raise APIStop('API missing or ambiguous final-answer message; no retry')
    texts = [part['text'] for part in selected.get('content', [])]
    if not texts:
        raise APIStop('API empty reply; no retry')
    usage = response.get('usage', {})
    for key in ('input_tokens', 'output_tokens'):
        if type(usage.get(key)) is not int or usage[key] < 0:
            raise APIStop('API missing usage; reservation retained')
    return dict(text='\n'.join(texts), thread_id=response['id'], model=response['model'],
                transport='openai_responses', usage=usage, tool_free=True)


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


def post_response(payload, timeout):
    key = os.environ.get('OPENAI_API_KEY')
    if not key:
        raise APIStop('OPENAI_API_KEY is not configured')
    if os.environ.get('OPENAI_BASE_URL'):
        raise APIStop('custom API endpoints are not allowed')
    request = urllib.request.Request('https://api.openai.com/v1/responses',
        data=json.dumps(payload, allow_nan=False).encode(),
        headers={'Authorization': 'Bearer ' + key, 'Content-Type': 'application/json'})
    # urllib has no application retry; redirects must not forward credentials.
    with urllib.request.build_opener(_NoRedirect()).open(request, timeout=timeout) as response:
        return json.load(response)


class APIBudget:
    """Shared across audits; reserve before dispatch, retain ambiguous charges."""
    def __init__(self, directory, *, cap_usd, max_calls, max_output_tokens):
        if (type(cap_usd) not in (int, float) or not math.isfinite(cap_usd) or cap_usd <= 0
                or type(max_calls) is not int or not 1 <= max_calls <= 48
                or type(max_output_tokens) is not int or not 1 <= max_output_tokens <= 128000):
            raise ValueError('finite positive API cap and bounded call/output limits required')
        self.directory = Path(directory)
        self.directory.mkdir(parents=True, exist_ok=False, mode=0o700)
        self.cap = cap_usd
        self.max_calls = max_calls
        self.max_output = max_output_tokens
        self.reservation = (CONTEXT * INPUT_RATE + max_output_tokens * OUTPUT_RATE) / 1e6
        self.charged = 0.0
        self.calls = 0
        self.failed = False
        self.save()

    def save(self):
        atomic_json(self.directory/'budget.json', dict(cap_usd=self.cap, calls=self.calls,
            conservative_charged_usd=self.charged, reservation_usd=self.reservation,
            failed=self.failed, accounting='upper bound at pinned standard rates; not invoice'))

    def reserve(self, payload):
        if self.failed or self.calls >= self.max_calls or self.charged + self.reservation > self.cap:
            raise APIStop('API budget admission stopped; no retry')
        self.calls += 1
        self.charged += self.reservation
        directory = self.directory/f'call_{self.calls:04d}'
        directory.mkdir(mode=0o700)
        atomic_json(directory/'request.json', payload)
        self.failed = True  # remains locked if process dies or response is ambiguous
        self.save()
        return directory

    def settle(self, response):
        usage = response['usage']
        if usage['input_tokens'] > CONTEXT or usage['output_tokens'] > self.max_output:
            raise APIStop('API usage exceeded declared limits; stop and reconcile')
        cost = (usage['input_tokens'] * INPUT_RATE + usage['output_tokens'] * OUTPUT_RATE) / 1e6
        self.charged += cost - self.reservation
        self.failed = False
        self.save()


class ResponsesTransport:
    def __init__(self, budget, *, timeout=900, send=post_response):
        self.budget = budget
        self.timeout = timeout
        self.send = send
        self.history = []
        self.last_id = None

    def complete(self, prompt, thread_id=None):
        if thread_id != self.last_id:
            raise APIStop('API conversation identity changed')
        history = self.history + [dict(role='user', content=prompt)]
        payload = dict(model=MODEL, instructions="Answer the user's request.",
            input=history, store=False, reasoning=dict(effort='max', context='all_turns'),
            tools=[], tool_choice='none', service_tier='default',
            max_output_tokens=self.budget.max_output, truncation='disabled')
        directory = self.budget.reserve(payload)
        try:
            response = self.send(payload, self.timeout)
            atomic_json(directory/'response.json', response)
            audit = audit_response(response)
            self.budget.settle(response)
        except BaseException as exc:
            # Never serialize SDK/HTTP exception strings: they can contain secrets.
            self.budget.failed = True
            self.budget.save()
            atomic_json(directory/'failure.json', dict(status='stopped_no_retry', error_type=type(exc).__name__))
            raise APIStop('API request failed or response invalid; no retry; inspect receipt') from None
        self.history = history + response['output']
        self.last_id = response['id']
        return dict(response=response, audit=audit, returncode=0, transport='openai_responses')
