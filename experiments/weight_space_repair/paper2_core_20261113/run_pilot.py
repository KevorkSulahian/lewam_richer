"""P2 E/F pilot launcher: four declared sessions, run once each, no retry or reallocation.

Authorization (user, 2026-11-13): "yes run both local robot runs at no cost and the pilot
itself, but the 10$ cap should be a warning not a stop". Binding: PILOT_AUTHORIZATION.json.

Spend rule: the $50 aggregate is a hard stop. $10 per session is a recorded warning only.
To keep one session from starving the others, the ledger always keeps $10 available for
every declared session that has not started yet (``unstarted_floor_usd``).

Usage (from lewam/, native runtime):
  run_pilot.py --setup SETUP_DIR --output OUT_DIR            # live pilot
  run_pilot.py --setup SETUP_DIR --output OUT_DIR --smoke    # stub transport, one session, no API
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path

from weight_space_repair.checkpoints import sha256_file
from weight_space_repair.wsp_api_bounded import PUBLISHED_RATES_20261113, BoundedResponsesTransport, SharedLedger
from weight_space_repair.wsp_feedback import FeedbackBackend
from weight_space_repair.wsp_io import atomic_json
from weight_space_repair.wsp_kernel import PersistentKernel, check_code
from weight_space_repair.wsp_service import ForwardService
from weight_space_repair.wsp_session_v3 import run_session
from weight_space_repair.wsp_store import PatchLimits, patch_identity

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
PYTHON = REPO.parent / 'artifacts/research_v2/native_runtime/bin/python'
AUTHORIZATION = HERE / 'PILOT_AUTHORIZATION.json'
ORDER = ['original_E', 'original_F', 'rich_E', 'rich_F']


def available_usd(auth):
    """The $50 hard cap less the conservative charges of earlier attempts under this authorization."""
    return round(auth['aggregate_hard_cap_usd'] - sum(p['charged_usd'] for p in auth.get('prior_attempts', [])), 6)


def ledger_declaration(auth, sessions):
    cap = available_usd(auth)
    return dict(aggregate_cap_usd=cap, rates=dict(PUBLISHED_RATES_20261113),
                sessions={s: dict(cap_usd=cap, max_calls=auth['max_api_calls_per_session'],
                                  warn_usd=auth['per_session_warning_usd']) for s in sessions},
                unstarted_floor_usd=auth['unstarted_session_floor_usd'])


def load_api_key():
    """Load only OPENAI_API_KEY from the git-ignored lewam/.env; never print or persist it."""
    if os.environ.get('OPENAI_BASE_URL'):
        raise PermissionError('custom API endpoints are not allowed')
    if os.environ.get('OPENAI_API_KEY'):
        return
    for line in (REPO / '.env').read_text().splitlines():
        name, _, value = line.partition('=')
        if name.strip() == 'OPENAI_API_KEY' and value.strip():
            os.environ['OPENAI_API_KEY'] = value.strip().strip('"').strip("'")
            return
    raise PermissionError('OPENAI_API_KEY not configured')


def run_one(name, spec, setup, root, ledger, auth, *, send=None, minimum=None):
    budgets = setup['budgets']
    limits = PatchLimits(**setup['limits'])
    catalog = json.loads(Path(spec['catalog']).read_text())
    prompt = Path(spec['prompt']).read_text()
    if sha256_file(spec['prompt']) != spec['prompt_sha256'] or sha256_file(spec['catalog']) != spec['catalog_sha256']:
        raise ValueError('prompt or catalog changed after preparation')
    root.mkdir(parents=True, exist_ok=False, mode=0o700)
    with PersistentKernel(Path(spec['checkpoint']), root / 'kernel', python=PYTHON,
                          expected_sha256=spec['checkpoint_sha256'], editable=setup['support'], limits=limits,
                          code_runs=budgets['kernel_cells'], cell_timeout=budgets['cell_seconds'],
                          memory_gib=budgets['kernel_memory_gib']) as kernel:
        kernel.start()
        base_run = kernel.run

        def kernel_run(code):
            # Protocol refusals and an exhausted cell budget are fed back, not fatal; refusals count as cells.
            try:
                check_code(code)
            except (ValueError, SyntaxError) as exc:
                if kernel.calls >= kernel.limit:
                    return dict(ok=False, executed=False, error='kernel cell budget exhausted')
                kernel.calls += 1
                refusal = dict(ok=False, executed=False, error=f'protocol refusal: {exc}',
                               note='Use torch, numpy and math only; no file access, model execution or gradients.')
                atomic_json(root / 'kernel_refusals' / f'{kernel.calls:04d}.json', dict(code=code, **refusal))
                return refusal
            if kernel.calls >= kernel.limit:
                return dict(ok=False, executed=False, error='kernel cell budget exhausted')
            result = base_run(code)
            print(json.dumps(dict(session=name, event='kernel_cell', ok=result.get('ok'))), flush=True)
            return result
        kernel.run = kernel_run

        class Adapter:
            def __call__(self, request):
                print(json.dumps(dict(session=name, event='forward', kind=request['kind'], model=request['model'],
                                      cases=request['case_ids'])), flush=True)
                return FeedbackBackend(checkpoint=spec['checkpoint'], checkpoint_sha256=spec['checkpoint_sha256'],
                    config=setup['config'], config_sha256=setup['config_sha256'], catalog=catalog,
                    output=root / 'kernel/work/forward', editable=setup['support'], limits=vars(limits),
                    patch=kernel.submission, dataset=setup['dataset'], dataset_sha256=setup['dataset_sha256'],
                    maximum_episode_seconds=budgets['episode_seconds'])(request)
        service = ForwardService(root / 'forward_requests', execution_enabled=True, case_catalog=catalog,
            budgets=dict(snapshot=budgets['snapshot_units'], rollout=budgets['episode_units']), backend=Adapter(),
            candidate_identity=lambda: patch_identity(kernel.submission) if kernel.submission else None)
        options = dict(send=send) if send else {}
        transport = BoundedResponsesTransport(ledger, name, max_output_tokens=auth['max_output_tokens'],
            max_initial_prompt_bytes=auth['initial_prompt_byte_cap'], max_feedback_bytes=auth['feedback_byte_cap'],
            receipts=root / 'api_receipts', timeout=auth['api_timeout_seconds'], **options)
        complete = transport.complete

        def logged_complete(message, thread_id=None, *, final_only=False):
            print(json.dumps(dict(session=name, event='api_call', final_only=final_only, bytes=len(message.encode()))),
                  flush=True)
            out = complete(message, thread_id, final_only=final_only)
            print(json.dumps(dict(session=name, event='api_returned', usage=out['response'].get('usage'))), flush=True)
            return out
        transport.complete = logged_complete
        contract = dict(feedback_protocol='complete_outcomes_v1', status='authorized_frozen', execution_enabled=True,
            transport='openai_responses_bounded', session_id=name, session_cap_usd=available_usd(auth),
            max_llm_turns=auth['max_api_calls_per_session'],
            minimum_native_validation_episodes=minimum or budgets['min_validation_cases'],
            feedback_byte_cap=auth['feedback_byte_cap'], reserved_final_practice_units=budgets['reserved_units'],
            prompt_sha256=spec['prompt_sha256'])
        endpoint = run_session(contract, root / 'session', prompt=prompt, kernel=kernel, service=service,
                               transport=transport)
    return endpoint


def main(args):
    auth = json.loads(AUTHORIZATION.read_text())
    setup_dir = Path(args.setup)
    setup = json.loads((setup_dir / 'SETUP.json').read_text())
    if sha256_file(setup_dir / 'SETUP.json') != auth['setup_sha256'] and not args.smoke:
        raise ValueError('setup differs from the authorized setup')
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=False, mode=0o700)
    names = ORDER[:1] if args.smoke else ORDER
    if args.smoke:
        send = smoke_sender(setup)  # scripted replies; nothing is sent to any API
        decl = ledger_declaration(auth, names)
    else:
        load_api_key()
        send = None
        decl = ledger_declaration(auth, names)
    ledger = SharedLedger(output / 'ledger', create=True, **decl)
    atomic_json(output / 'intent.json', dict(authorization=auth, authorization_sha256=sha256_file(AUTHORIZATION),
        setup_sha256=sha256_file(setup_dir / 'SETUP.json'), sessions=names, smoke=args.smoke,
        rule='each declared session runs exactly once in fixed order; no retry, no reallocation'))
    results = {}
    started = time.monotonic()
    for name in names:
        print(json.dumps(dict(session=name, event='start')), flush=True)
        t0 = time.monotonic()
        try:
            endpoint = run_one(name, setup['sessions'][name], setup, output / name, ledger, auth, send=send,
                               minimum=1 if args.smoke else None)
            row = dict(endpoint_class=endpoint, seconds=time.monotonic() - t0)
        except Exception as exc:  # harness failure outside the driver: recorded, never retried
            row = dict(endpoint_class='infrastructure_stopped', error=f'{type(exc).__name__}: {exc}',
                       seconds=time.monotonic() - t0)
            atomic_json(output / name / 'endpoint_launcher.json', row) if (output / name).exists() else None
        own = ledger.state()['session_state'][name]
        row.update(charged_usd=own['charged_usd'], api_calls=own['calls'])
        results[name] = row
        atomic_json(output / 'results.json', results)
        print(json.dumps(dict(session=name, event='end', **row)), flush=True)
        # A first-call transport failure (e.g. credentials) would recur in every session: stop, do not burn reservations.
        state = ledger.state()
        settled = [c for c in state['calls'] if c['id'].startswith(name + '/') and c['status'].startswith('settled')]
        if row['endpoint_class'] == 'infrastructure_stopped' and not settled and own['calls']:
            atomic_json(output / 'shared_infrastructure_stop.json', dict(session=name, row=row,
                not_started=[n for n in names if n not in results]))
            break
    state = ledger.state()
    atomic_json(output / 'completion.json', dict(status='pilot_finished', results=results,
        not_started=[n for n in names if n not in results], aggregate_charged_usd=state['charged_usd'],
        warnings=state.get('warnings', []), seconds=time.monotonic() - started, accounting=state['accounting'],
        repair_claim=False))
    return results


def smoke_sender(setup):
    """Scripted replies: one edit cell, one paired rollout on one D case, then a final reply."""
    rollout_case = sorted(k for k in json.loads(Path(setup['sessions']['original_E']['catalog']).read_text())
                          if k.startswith('D') and '_s' not in k)[0]
    replies = ['```python\n# smoke: tiny edit on the action-output bias\nb = load("action_out.1.bias")\n'
               'b[6] = b[6] + 0.01\nsave_edit("action_out.1.bias", b)\nedited()\n```',
               '```forward\n' + json.dumps(dict(kind='rollout', model='both', case_ids=[rollout_case])) + '\n```',
               'Smoke test final reply.']
    count = [0]

    def send(payload, timeout):
        count[0] += 1
        return dict(status='completed', model='gpt-6-astra', id=f'resp_smoke_{count[0]}',
                    usage=dict(input_tokens=1000, output_tokens=50),
                    output=[dict(type='message', role='assistant', phase='final_answer',
                                 content=[dict(type='output_text', text=replies[count[0] - 1])])])
    return send


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--setup', required=True)
    parser.add_argument('--output', required=True)
    parser.add_argument('--smoke', action='store_true')
    main(parser.parse_args())
