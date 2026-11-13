"""Build BUDGET_TABLE.json for the proposed four-session E/F pilot (no API/native calls).

Two views per configuration:
  * guaranteed: calls admissible if EVERY call uses the full output cap and every
    feedback prompt uses the full character cap (worst case; what can be promised);
  * historical replay: the 25 settled calls of the 2026-11-10 v2 diagnosis sessions are
    replayed offline through the real BoundedResponsesTransport/SharedLedger (mock send
    returning the saved responses) to show where admission would stop in practice.
Usage (from lewam/): PYTHONPATH=experiments/weight_space_repair python <this> <v2 run dir> --output <json>
"""
import argparse
import json
from pathlib import Path
import tempfile

from weight_space_repair.wsp_api import APIStop
from weight_space_repair.wsp_api_bounded import (PUBLISHED_RATES_20261113, BoundedResponsesTransport,
                                                 SharedLedger, cost_usd)

SESSION_CAP = 10.0
AGGREGATE_CAP = 50.0
INITIAL_PROMPT_BYTES = 80_000  # proposed cap for the first rendered task prompt (v2 initial prompt: 71,844 bytes)


def sessions_from(run):
    calls = sorted(Path(run, 'api_budget').glob('call_*'))
    out = []
    for call in calls:
        request = json.loads((call / 'request.json').read_text())
        response = json.loads((call / 'response.json').read_text())
        if len(request['input']) == 1:
            out.append([])
        out[-1].append((request['input'][-1]['content'], response))
    return out


def guaranteed(max_output, feedback_chars):
    rates = PUBLISHED_RATES_20261113
    calls, spent, prior, text = 0, 0.0, 0, INITIAL_PROMPT_BYTES
    while True:
        bound = text + prior + 2048 + 64 * (1 + 3 * calls)
        reserve = cost_usd(bound, max_output, rates)
        final_bound = bound + max_output + feedback_chars + 192
        final = cost_usd(final_bound, max_output, rates)
        if spent + reserve + final > SESSION_CAP:
            # one declared final-only call may still use the final reserve
            return dict(ordinary_calls_guaranteed=calls, plus_final_only=int(spent + reserve <= SESSION_CAP),
                        worst_case_spend_usd=round(spent, 4))
        spent += reserve  # worst case: actual equals the bound
        calls += 1
        prior += max_output
        text += feedback_chars


def replay(sessions, max_output, feedback_chars):
    results = []
    with tempfile.TemporaryDirectory() as tmp:
        names = {f's{i}': dict(cap_usd=SESSION_CAP, max_calls=12) for i in range(len(sessions))}
        led = SharedLedger(Path(tmp) / 'ledger', aggregate_cap_usd=max(AGGREGATE_CAP, SESSION_CAP * len(names)),
                           rates=PUBLISHED_RATES_20261113, sessions=names, create=True)
        for (name, turns) in zip(names, sessions):
            queue = iter(r for _, r in turns)
            t = BoundedResponsesTransport(led, name, max_output_tokens=max_output,
                max_initial_prompt_bytes=INITIAL_PROMPT_BYTES, max_feedback_bytes=feedback_chars, receipts=Path(tmp) / name,
                send=lambda payload, timeout: next(queue))
            thread, admitted, stop = None, 0, 'historical session ended'
            for prompt, response in turns:
                if response['usage']['output_tokens'] > max_output:
                    stop = 'historical output above this cap'
                    break
                try:
                    thread = t.complete(prompt, thread)['audit']['thread_id']
                    admitted += 1
                except APIStop as exc:
                    stop = str(exc)
                    break
            own = led.state()['session_state'][name]
            results.append(dict(historical_calls=len(turns), admitted=admitted, stop=stop,
                                spend_usd=round(own['charged_usd'], 4)))
    return results


def main():
    p = argparse.ArgumentParser()
    p.add_argument('run')
    p.add_argument('--output', required=True)
    a = p.parse_args()
    sessions = sessions_from(a.run)
    configs = []
    for max_output in (16000, 8000):
        for feedback in (12000, 8000):
            configs.append(dict(max_output_tokens=max_output, feedback_byte_cap=feedback,
                guaranteed=guaranteed(max_output, feedback), historical_replay=replay(sessions, max_output, feedback)))
    table = dict(status='review_draft_not_authorization', session_cap_usd=SESSION_CAP,
        sessions=4, allocated_usd=4 * SESSION_CAP, unallocated_usd=AGGREGATE_CAP - 4 * SESSION_CAP,
        aggregate_cap_usd=AGGREGATE_CAP, initial_prompt_byte_cap=INITIAL_PROMPT_BYTES,
        rates=PUBLISHED_RATES_20261113,
        pricing_source='https://developers.openai.com/api/docs/models/gpt-6-astra (fetched 2026-11-13)',
        accounting='conservative bound at cache-write input rate; not an invoice; cached-input discounts ignored',
        historical_source=str(a.run), configurations=configs,
        legacy_full_context_reservation_usd=27.45,
        note='Historical replay reuses diagnosis-only sessions (different task/prompt); it estimates, not predicts, pilot usage.')
    Path(a.output).write_text(json.dumps(table, indent=2, sort_keys=True) + '\n')
    for c in configs:
        print(c['max_output_tokens'], c['feedback_byte_cap'], c['guaranteed'],
              [(r['admitted'], r['historical_calls'], r['spend_usd']) for r in c['historical_replay']])


if __name__ == '__main__':
    main()
