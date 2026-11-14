"""P3-partial replication launcher: four more rich E/F sessions with the byte-identical pilot recipe.

Authorization: REPLICATION_AUTHORIZATION.json (user, 2026-11-15). Each declared session runs once in fixed order;
no retry, no reallocation. The ledger cap is the $50 hard cap less all earlier charges (v1 + v2 pilot).
Reuses run_pilot.run_one unchanged; only the session list, ledger floor and authorization differ.

Usage (from lewam/, native runtime, PYTHONPATH=.:experiments/weight_space_repair):
  run_replication.py --setup SETUP_DIR --output OUT_DIR            # live
  run_replication.py --setup SETUP_DIR --output OUT_DIR --smoke    # stub transport, first session only, no API
"""
import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import run_pilot  # noqa: E402
from weight_space_repair.checkpoints import sha256_file  # noqa: E402
from weight_space_repair.wsp_api_bounded import SharedLedger  # noqa: E402
from weight_space_repair.wsp_io import atomic_json  # noqa: E402

AUTHORIZATION = Path(__file__).resolve().parent / 'REPLICATION_AUTHORIZATION.json'


def plan(auth, setup, smoke=False):
    names = auth['order'][:1] if smoke else list(auth['order'])
    specs = {n: setup['sessions'][auth['sessions'][n]] for n in names}
    return names, specs, run_pilot.ledger_declaration(auth, names)


def main(args):
    auth = json.loads(AUTHORIZATION.read_text())
    setup_dir = Path(args.setup)
    setup = json.loads((setup_dir / 'SETUP.json').read_text())
    if sha256_file(setup_dir / 'SETUP.json') != auth['setup_sha256']:
        raise ValueError('setup differs from the authorized (pilot) setup')
    names, specs, decl = plan(auth, setup, args.smoke)
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=False, mode=0o700)
    send = run_pilot.smoke_sender(setup) if args.smoke else None
    if not args.smoke:
        run_pilot.load_api_key()
    ledger = SharedLedger(output / 'ledger', create=True, **decl)
    atomic_json(output / 'intent.json', dict(authorization=auth, authorization_sha256=sha256_file(AUTHORIZATION),
        setup_sha256=sha256_file(setup_dir / 'SETUP.json'), sessions=names, smoke=args.smoke,
        rule='each declared session runs exactly once in fixed order; no retry, no reallocation'))
    results, started = {}, time.monotonic()
    for name in names:
        print(json.dumps(dict(session=name, event='start', recipe=auth['sessions'][name])), flush=True)
        t0 = time.monotonic()
        try:
            endpoint = run_pilot.run_one(name, specs[name], setup, output / name, ledger, auth, send=send,
                                         minimum=1 if args.smoke else None)
            row = dict(endpoint_class=endpoint, seconds=time.monotonic() - t0)
        except Exception as exc:  # recorded, never retried
            row = dict(endpoint_class='infrastructure_stopped', error=f'{type(exc).__name__}: {exc}',
                       seconds=time.monotonic() - t0)
        own = ledger.state()['session_state'][name]
        row.update(recipe=auth['sessions'][name], charged_usd=own['charged_usd'], api_calls=own['calls'])
        results[name] = row
        atomic_json(output / 'results.json', results)
        print(json.dumps(dict(session=name, event='end', **row)), flush=True)
        state = ledger.state()
        settled = [c for c in state['calls'] if c['id'].startswith(name + '/') and c['status'].startswith('settled')]
        if row['endpoint_class'] == 'infrastructure_stopped' and not settled and own['calls']:
            atomic_json(output / 'shared_infrastructure_stop.json', dict(session=name, row=row,
                        not_started=[n for n in names if n not in results]))
            break
    state = ledger.state()
    atomic_json(output / 'completion.json', dict(status='replication_finished', results=results,
        not_started=[n for n in names if n not in results], aggregate_charged_usd=state['charged_usd'],
        warnings=state.get('warnings', []), seconds=time.monotonic() - started, accounting=state['accounting'],
        repair_claim=False))
    return results


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--setup', required=True)
    p.add_argument('--output', required=True)
    p.add_argument('--smoke', action='store_true')
    main(p.parse_args())
