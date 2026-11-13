import json
import threading

import pytest

from weight_space_repair.wsp_api import APIStop
from weight_space_repair.wsp_api_bounded import (PUBLISHED_RATES_20261113, BoundedResponsesTransport, SharedLedger,
                                                 cost_usd, input_token_bound)

RATES = dict(PUBLISHED_RATES_20261113)
SESSIONS = {f's{i}': dict(cap_usd=10.0, max_calls=12) for i in range(4)}


def response(text='final', identifier='resp_1', input_tokens=100, output_tokens=20):
    return dict(id=identifier, model='gpt-6-astra', status='completed',
        output=[dict(type='reasoning', encrypted_content='synthetic'),
                dict(type='message', role='assistant', content=[dict(type='output_text', text=text)])],
        usage=dict(input_tokens=input_tokens, output_tokens=output_tokens))


def ledger(tmp_path, cap=50.0, sessions=SESSIONS, create=True):
    return SharedLedger(tmp_path / 'ledger', aggregate_cap_usd=cap, rates=RATES, sessions=sessions, create=create)


def transport(tmp_path, led, session='s0', send=None, max_output=8000, max_prompt=30000):
    return BoundedResponsesTransport(led, session, max_output_tokens=max_output, max_initial_prompt_bytes=max_prompt,
        max_feedback_bytes=max_prompt, receipts=tmp_path / f'receipts_{session}', send=send)


def test_bound_dominates_text_tokens_and_rejects_images():
    payload = dict(input=[dict(role='user', content='é' * 1000)])
    assert input_token_bound(payload, 0) >= 2000  # 1000 two-byte characters
    assert input_token_bound(payload, 500) == input_token_bound(payload, 0) + 500
    replay = dict(input=[dict(role='user', content='x'), dict(type='reasoning', encrypted_content='z' * 10**6)])
    assert input_token_bound(replay, 7) < 3000  # encrypted bytes are bounded by billed output tokens instead
    with pytest.raises(APIStop, match='unknown history'):
        input_token_bound(dict(input=[dict(type='function_call')]), 0)


def test_long_context_tier_applies_to_whole_request():
    assert cost_usd(272_000, 1000, RATES) == pytest.approx((272_000 * 12.5 + 1000 * 50) / 1e6)
    assert cost_usd(272_001, 1000, RATES) == pytest.approx((272_001 * 25 + 1000 * 75) / 1e6)
    with pytest.raises(APIStop, match='plain-text'):
        input_token_bound(dict(input=[dict(role='user', content=[dict(type='input_image')])]), 0)


def test_declaration_rejects_oversubscribed_caps(tmp_path):
    with pytest.raises(ValueError, match='exceed'):
        ledger(tmp_path, cap=30.0)
    with pytest.raises(ValueError):
        SharedLedger(tmp_path / 'x', aggregate_cap_usd=50, rates=dict(standard_input_usd_per_million=1), sessions=SESSIONS,
                     create=True)


def test_reopen_requires_identical_declaration(tmp_path):
    ledger(tmp_path)
    ledger(tmp_path, create=False)
    with pytest.raises(ValueError, match='differs'):
        SharedLedger(tmp_path / 'ledger', aggregate_cap_usd=50.0, rates=dict(RATES, standard_output_usd_per_million=40.0),
                     sessions=SESSIONS)
    with pytest.raises(FileExistsError):
        ledger(tmp_path)


def test_ten_dollar_session_admitted_and_settled_to_actual(tmp_path):
    led = ledger(tmp_path)
    seen = []

    def send(payload, timeout):
        seen.append(payload)
        return response(identifier=f'resp_{len(seen)}', input_tokens=20000, output_tokens=1500)

    t = transport(tmp_path, led, send=send)
    first = t.complete('task ' * 5000)
    t.complete('feedback', first['audit']['thread_id'])
    state = led.state()
    assert state['session_state']['s0']['calls'] == 2
    assert state['charged_usd'] == pytest.approx(2 * cost_usd(20000, 1500, RATES))
    assert not state['session_state']['s0']['locked']
    assert seen[1]['input'][1]['encrypted_content'] == 'synthetic'
    assert seen[0]['tools'] == [] and seen[0]['tool_choice'] == 'none' and seen[0]['store'] is False
    assert t.prior_output_tokens == 3000


def test_final_reserve_blocks_ordinary_turn_but_admits_declared_final(tmp_path):
    sessions = dict(s0=dict(cap_usd=0.9, max_calls=12))
    led = ledger(tmp_path, cap=0.9, sessions=sessions)
    calls = []
    t = transport(tmp_path, led, send=lambda p, s: calls.append(1) or response(), max_output=8000, max_prompt=4000)
    plan = t.plan('task')
    assert plan['reservation_usd'] < 0.9 < plan['reservation_usd'] + plan['final_reserve_usd']
    with pytest.raises(APIStop, match='final-response reserve'):
        t.complete('task')
    assert not calls and led.state()['charged_usd'] == 0
    t.complete('task', final_only=True)
    assert calls == [1]


def test_ambiguous_failure_retains_reservation_locks_only_that_session(tmp_path):
    led = ledger(tmp_path)

    def broken(payload, timeout):
        raise TimeoutError('secret must not enter receipt')

    t = transport(tmp_path, led, send=broken)
    reservation = t.plan('task')['reservation_usd']
    with pytest.raises(APIStop):
        t.complete('task')
    with pytest.raises(APIStop, match='locked'):
        t.complete('task')
    state = led.state()
    assert state['charged_usd'] == pytest.approx(reservation)
    assert state['calls'][0]['status'] == 'ambiguous_reservation_retained'
    assert 'secret' not in (tmp_path / 'receipts_s0/call_0001/failure.json').read_text()
    other = transport(tmp_path, led, session='s1', send=lambda p, s: response())
    other.complete('task')
    assert led.state()['session_state']['s1']['calls'] == 1


@pytest.mark.parametrize('change', [{'model': 'other'}, {'status': 'incomplete'}, {'usage': {}},
                                    {'output': [dict(type='function_call')]}])
def test_invalid_response_keeps_reservation(tmp_path, change):
    led = ledger(tmp_path)
    r = response()
    r.update(change)
    t = transport(tmp_path, led, send=lambda p, s: r)
    reservation = t.plan('task')['reservation_usd']
    with pytest.raises(APIStop):
        t.complete('task')
    assert led.state()['charged_usd'] == pytest.approx(reservation)


def test_bound_violation_debits_actual_and_stops(tmp_path):
    led = ledger(tmp_path)
    t = transport(tmp_path, led, send=lambda p, s: response(input_tokens=10_000_000))
    with pytest.raises(APIStop, match='exceeded the declared bound'):
        t.complete('task')
    state = led.state()
    assert state['charged_usd'] == pytest.approx(cost_usd(10_000_000, 20, RATES))
    assert state['session_state']['s0']['locked']
    assert state['calls'][0]['status'] == 'settled_bound_exceeded'


def test_session_and_aggregate_caps_and_call_limit(tmp_path):
    sessions = dict(s0=dict(cap_usd=5.0, max_calls=1), s1=dict(cap_usd=5.0, max_calls=12))
    led = ledger(tmp_path, cap=10.0, sessions=sessions)
    t = transport(tmp_path, led, send=lambda p, s: response(), max_output=1000, max_prompt=1000)
    t.complete('task')
    with pytest.raises(APIStop, match='call budget'):
        t.complete('again', 'resp_1')


def test_prompt_cap_enforced_before_admission(tmp_path):
    led = ledger(tmp_path)
    t = transport(tmp_path, led, send=lambda p, s: response(), max_prompt=10)
    with pytest.raises(APIStop, match='byte cap'):
        t.complete('x' * 11)
    assert led.state()['charged_usd'] == 0


def test_concurrent_sessions_never_exceed_aggregate(tmp_path):
    sessions = {f's{i}': dict(cap_usd=2.5, max_calls=48) for i in range(4)}
    led = ledger(tmp_path, cap=10.0, sessions=sessions)
    errors = []

    def worker(name):
        t = transport(tmp_path, SharedLedger(tmp_path / 'ledger', aggregate_cap_usd=10.0, rates=RATES,
                      sessions=sessions), session=name, max_output=2000, max_prompt=2000,
                      send=lambda p, s: response(identifier=f'resp_{name}', input_tokens=1, output_tokens=1))
        thread = None
        for _ in range(48):
            try:
                thread = t.complete('task', thread)['audit']['thread_id']
            except APIStop as exc:
                errors.append(str(exc))
                return

    threads = [threading.Thread(target=worker, args=(n,)) for n in sessions]
    for th in threads:
        th.start()
    for th in threads:
        th.join()
    state = led.state()
    assert state['charged_usd'] <= 10.0
    for name, own in state['session_state'].items():
        assert own['charged_usd'] <= 2.5 + 1e-9
    assert sum(own['calls'] for own in state['session_state'].values()) == len(state['calls'])
    json.dumps(state)


def test_warn_usd_is_recorded_not_a_stop_and_floor_protects_unstarted(tmp_path):
    sessions = dict(a=dict(cap_usd=50.0, max_calls=12, warn_usd=0.001), b=dict(cap_usd=50.0, max_calls=12, warn_usd=10.0))
    ledger = SharedLedger(tmp_path / 'ledger', aggregate_cap_usd=50.0, rates=RATES, sessions=sessions, create=True,
                          unstarted_floor_usd=10.0)
    request = dict(input_token_bound=1000, max_output_tokens=10)
    first = ledger.admit('a', reservation_usd=1.0, final_reserve_usd=0.0, final_only=False, request=request)
    ledger.settle(first, actual_usd=0.5, within_bound=True)
    state = ledger.state()
    assert state['warnings'] == [dict(session='a', warn_usd=0.001, charged_usd=0.5, after_call=1,
                                      effect='warning only; not a stop')]
    second = ledger.admit('a', reservation_usd=1.0, final_reserve_usd=0.0, final_only=False, request=request)
    ledger.settle(second, actual_usd=0.5, within_bound=True)
    assert len(ledger.state()['warnings']) == 1  # recorded once
    # 'b' has not started: 'a' may use at most 50 - 10 - spent.
    assert ledger.would_admit('a', reservation_usd=38.9, final_reserve_usd=0.0, final_only=False)
    assert not ledger.would_admit('a', reservation_usd=39.1, final_reserve_usd=0.0, final_only=False)
    with pytest.raises(APIStop, match='unstarted'):
        ledger.admit('a', reservation_usd=39.1, final_reserve_usd=0.0, final_only=False, request=request)
    assert ledger.would_admit('b', reservation_usd=48.9, final_reserve_usd=0.0, final_only=False)
    assert not ledger.would_admit('b', reservation_usd=49.1, final_reserve_usd=0.0, final_only=False)


def test_floor_declaration_must_fit_aggregate(tmp_path):
    sessions = {n: dict(cap_usd=50.0, max_calls=12) for n in 'abcd'}
    with pytest.raises(ValueError):
        SharedLedger(tmp_path / 'x', aggregate_cap_usd=50.0, rates=RATES, sessions=sessions, create=True)
    with pytest.raises(ValueError, match='floor'):
        SharedLedger(tmp_path / 'y', aggregate_cap_usd=50.0, rates=RATES, sessions=sessions, create=True,
                     unstarted_floor_usd=13.0)
    SharedLedger(tmp_path / 'z', aggregate_cap_usd=50.0, rates=RATES, sessions=sessions, create=True,
                 unstarted_floor_usd=10.0)


def _message(text):
    return dict(type='message', role='assistant', phase='final_answer', content=[dict(type='output_text', text=text)])


def test_identical_repeated_final_answers_collapse_but_different_ones_stop():
    from weight_space_repair.wsp_api_bounded import audit_response
    base = dict(status='completed', model='gpt-6-astra', id='resp_x', usage=dict(input_tokens=1, output_tokens=1))
    same = dict(base, output=[dict(type='reasoning'), _message('A'), dict(type='reasoning'), _message('A')])
    assert audit_response(same)['text'] == 'A'
    with pytest.raises(APIStop, match='ambiguous'):
        audit_response(dict(base, output=[_message('A'), _message('B')]))
