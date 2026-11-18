"""Paper 2 grasp sessions (G1-G3): run once each in fixed order; no retry or reallocation.

Authorization: GRASP_AUTHORIZATION.json (new $50 direct-API cap, user 2026-11-16/18). Spec: GRASP_SESSIONS_SPEC.md.
Usage (from lewam/, native runtime, PYTHONPATH=.:experiments/weight_space_repair, MUJOCO_GL=egl):
  run_grasp.py --setup SETUP_DIR --output OUT_DIR [--smoke]
--smoke uses a scripted stub transport (no API) for one session.
"""
import argparse
import json
import sys
import time
from pathlib import Path

from weight_space_repair.checkpoints import sha256_file
from weight_space_repair.wsp_api_bounded import PUBLISHED_RATES_20261113, BoundedResponsesTransport, SharedLedger
from weight_space_repair.wsp_grasp import GraspFeedbackBackend
from weight_space_repair.wsp_io import atomic_json
from weight_space_repair.wsp_kernel import PersistentKernel, check_code
from weight_space_repair.wsp_service import ForwardService
from weight_space_repair.wsp_session_v4 import run_session
from weight_space_repair.wsp_store import PatchLimits, patch_identity

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / 'paper2_core_20261113'))
from run_pilot import PYTHON, load_api_key  # noqa: E402

AUTHORIZATION = HERE / 'GRASP_AUTHORIZATION.json'


def declaration(auth, names):
    cap = auth['aggregate_hard_cap_usd']
    return dict(aggregate_cap_usd=cap, rates=dict(PUBLISHED_RATES_20261113),
                sessions={s: dict(cap_usd=cap, max_calls=auth['max_api_calls_per_session'],
                                  warn_usd=auth['per_session_warning_usd']) for s in names},
                unstarted_floor_usd=auth['unstarted_session_floor_usd'])


def run_one(name, spec, setup, root, ledger, auth, *, send=None, minimum=None):
    b = setup['budgets']
    limits = PatchLimits(**setup['limits'])
    catalog = json.loads(Path(spec['catalog']).read_text())
    heldout_catalog = json.loads(Path(setup['heldout_catalog']).read_text())
    prompt = Path(spec['prompt']).read_text()
    if (sha256_file(spec['prompt']) != spec['prompt_sha256'] or sha256_file(spec['catalog']) != spec['catalog_sha256']
            or sha256_file(setup['heldout_catalog']) != setup['heldout_catalog_sha256']):
        raise ValueError('prompt or catalog changed after preparation')
    root.mkdir(parents=True, exist_ok=False, mode=0o700)
    with PersistentKernel(Path(spec['checkpoint']), root / 'kernel', python=PYTHON,
                          expected_sha256=spec['checkpoint_sha256'], editable=setup['support'], limits=limits,
                          code_runs=b['kernel_cells'], cell_timeout=b['cell_seconds'],
                          memory_gib=b['kernel_memory_gib']) as kernel:
        kernel.start()
        base_run = kernel.run

        def kernel_run(code):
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

        def backend(cat, out):
            def call(request):
                print(json.dumps(dict(session=name, event='forward', kind=request['kind'], model=request['model'],
                                      cases=request['case_ids'])), flush=True)
                return GraspFeedbackBackend(checkpoint=spec['checkpoint'], checkpoint_sha256=spec['checkpoint_sha256'],
                    config=setup['config'], config_sha256=setup['config_sha256'], catalog=cat, output=out,
                    editable=setup['support'], limits=vars(limits), patch=kernel.submission, dataset=setup['dataset'],
                    dataset_sha256=setup['dataset_sha256'], maximum_episode_seconds=b['episode_seconds'])(request)
            return call
        identity = (lambda: patch_identity(kernel.submission) if kernel.submission else None)
        service = ForwardService(root / 'forward_requests', execution_enabled=True, case_catalog=catalog,
            budgets=dict(snapshot=b['snapshot_units'], rollout=b['episode_units']),
            backend=backend(catalog, root / 'kernel/work/forward'), candidate_identity=identity)
        heldout = ForwardService(root / 'heldout_requests', execution_enabled=True, case_catalog=heldout_catalog,
            budgets=dict(snapshot=0, rollout=2 * b['heldout_checks'] * b['heldout_block']),
            backend=backend(heldout_catalog, root / 'heldout_work'), candidate_identity=identity)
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
        contract = dict(feedback_protocol='complete_outcomes_grasp_v1', status='authorized_frozen',
            execution_enabled=True, transport='openai_responses_bounded', session_id=name,
            session_cap_usd=auth['aggregate_hard_cap_usd'], max_llm_turns=b['max_api_calls'],
            minimum_native_validation_episodes=minimum or b['min_validation_cases'],
            feedback_byte_cap=auth['feedback_byte_cap'], reserved_final_practice_units=b['reserved_units'],
            heldout_checks=b['heldout_checks'], heldout_block=b['heldout_block'], prompt_sha256=spec['prompt_sha256'])
        return run_session(contract, root / 'session', prompt=prompt, kernel=kernel, service=service,
                           heldout=heldout, heldout_ids=setup['heldout_ids'], transport=transport)


def smoke_sender(spec):
    case = sorted(k for k, v in json.loads(Path(spec['catalog']).read_text()).items() if v['kind'] == 'rollout')[0]
    replies = ['```python\n# smoke: tiny edit on the action-output bias\nb = load("action_out.1.bias")\n'
               'b[6] = b[6] + 0.01\nsave_edit("action_out.1.bias", b)\nedited()\n```',
               '```forward\n' + json.dumps(dict(kind='rollout', model='both', case_ids=[case])) + '\n```',
               '```forward\n{"kind": "heldout_check"}\n```',
               'Smoke test final reply.']
    count = [0]

    def send(payload, timeout):
        count[0] += 1
        return dict(status='completed', model='gpt-6-astra', id=f'resp_smoke_{count[0]}',
                    usage=dict(input_tokens=1000, output_tokens=50),
                    output=[dict(type='message', role='assistant', phase='final_answer',
                                 content=[dict(type='output_text', text=replies[count[0] - 1])])])
    return send


def main(args):
    auth = json.loads(AUTHORIZATION.read_text())
    setup_dir = Path(args.setup)
    setup = json.loads((setup_dir / 'SETUP_G.json').read_text())
    if not args.smoke and sha256_file(setup_dir / 'SETUP_G.json') != auth['setup_sha256']:
        raise ValueError('setup differs from the authorized setup')
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=False, mode=0o700)
    names = auth['order'][:1] if args.smoke else auth['order']
    if args.smoke:
        send = smoke_sender(setup['sessions'][names[0]])
    else:
        load_api_key(); send = None
    ledger = SharedLedger(output / 'ledger', create=True, **declaration(auth, names))
    atomic_json(output / 'intent.json', dict(authorization_sha256=sha256_file(AUTHORIZATION),
        setup_sha256=sha256_file(setup_dir / 'SETUP_G.json'), sessions=names, smoke=args.smoke,
        rule='each declared session runs exactly once in fixed order; no retry, no reallocation'))
    results, started = {}, time.monotonic()
    for name in names:
        print(json.dumps(dict(session=name, event='start')), flush=True)
        t0 = time.monotonic()
        try:
            endpoint = run_one(name, setup['sessions'][name], setup, output / name, ledger, auth, send=send,
                               minimum=1 if args.smoke else None)
            row = dict(endpoint_class=endpoint, seconds=time.monotonic() - t0)
        except Exception as exc:  # recorded, never retried
            row = dict(endpoint_class='infrastructure_stopped', error=f'{type(exc).__name__}: {exc}',
                       seconds=time.monotonic() - t0)
        own = ledger.state()['session_state'][name]
        row.update(charged_usd=own['charged_usd'], api_calls=own['calls'])
        results[name] = row
        atomic_json(output / 'results.json', results)
        print(json.dumps(dict(session=name, event='end', **row)), flush=True)
        state = ledger.state()
        settled = [c for c in state['calls'] if c['id'].startswith(name + '/') and c['status'].startswith('settled')]
        if row['endpoint_class'] == 'infrastructure_stopped' and not settled and own['calls']:
            atomic_json(output / 'shared_infrastructure_stop.json', dict(session=name, row=row))
            break
    state = ledger.state()
    atomic_json(output / 'completion.json', dict(status='grasp_sessions_finished', results=results,
        not_started=[n for n in names if n not in results], aggregate_charged_usd=state['charged_usd'],
        warnings=state.get('warnings', []), seconds=time.monotonic() - started, accounting=state['accounting'],
        repair_claim=False))
    return results


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--setup', required=True); p.add_argument('--output', required=True)
    p.add_argument('--smoke', action='store_true')
    main(p.parse_args())
