"""Read back a finished P2 pilot run and write pilot_results.json plus a per-session summary (no new runs).

Usage (from lewam/): report_pilot.py RUN_DIR OUTPUT_JSON
"""
import json
import sys
from pathlib import Path

from weight_space_repair.checkpoints import sha256_file
from weight_space_repair.wsp_api_bounded import PUBLISHED_RATES_20261113, cost_usd

ORDER = ['original_E', 'original_F', 'rich_E', 'rich_F']


def session_summary(root):
    out = dict(endpoint=json.loads((root / 'session/endpoint.json').read_text()) if (root / 'session/endpoint.json').exists() else None)
    completion = root / 'session/completion.json'
    out['completion'] = json.loads(completion.read_text()) if completion.exists() else None
    calls = []
    for d in sorted((root / 'api_receipts').glob('call_*')):
        response = d / 'response.json'
        usage = json.loads(response.read_text()).get('usage') if response.exists() else None
        calls.append(dict(call=d.name, usage=usage and dict(input=usage['input_tokens'], output=usage['output_tokens']),
                          actual_usd=usage and cost_usd(usage['input_tokens'], usage['output_tokens'], PUBLISHED_RATES_20261113),
                          failure=json.loads((d / 'failure.json').read_text()) if (d / 'failure.json').exists() else None))
    out['api_calls'] = calls
    out['actual_usd_at_published_rates'] = sum(c['actual_usd'] or 0 for c in calls)
    forwards = []
    for p in sorted((root / 'forward_requests').glob('turn_*.json')):
        r = json.loads(p.read_text())
        row = dict(request_id=p.stem, status=r['status'], kind=r['kind'], units=r['units'], request=r['request'],
                   candidate_sha256=r.get('candidate_sha256'))
        if r['status'] == 'complete' and r['kind'] == 'rollout':
            row['outcomes'] = {case: {label: dict(success=v['native_success'], steps=v['steps'])
                                      for label, v in models.items()} for case, models in r['result'].items()}
        forwards.append(row)
    out['forward_requests'] = forwards
    out['refusals'] = sorted(p.parent.name for p in (root / 'session').glob('turn_*/refusal.json'))
    cells = [json.loads(p.read_text()) for p in sorted((root / 'kernel').glob('cell_*.json'))]
    out['kernel_cells'] = [dict(status=c['status'], ok=c.get('ok'), stats=c.get('stats'), error=c.get('error')) for c in cells]
    out['kernel_refusals'] = len(list((root / 'kernel_refusals').glob('*.json')))
    out['turns'] = len(list((root / 'session').glob('turn_*')))
    final = sorted((root / 'session').glob('turn_*/reply.txt'))
    out['final_reply_excerpt'] = final[-1].read_text()[:3000] if final else None
    return out


def main(run, output):
    run = Path(run)
    completion = json.loads((run / 'completion.json').read_text())
    ledger = json.loads((run / 'ledger/ledger.json').read_text())
    sessions = {n: session_summary(run / n) for n in ORDER if (run / n).exists()}
    result = dict(run=str(run), completion_sha256=sha256_file(run / 'completion.json'),
                  ledger_sha256=sha256_file(run / 'ledger/ledger.json'), launcher_results=completion['results'],
                  not_started=completion['not_started'], conservative_charged_usd=ledger['charged_usd'],
                  warnings=ledger.get('warnings', []), sessions=sessions,
                  actual_usd_at_published_rates=sum(s['actual_usd_at_published_rates'] for s in sessions.values()),
                  interpretation='feasibility pilot; practice outcomes only; no independent evaluation; no repair claim')
    Path(output).write_text(json.dumps(result, indent=1, sort_keys=True) + '\n')
    for n, s in sessions.items():
        print(n, s['endpoint'] and s['endpoint']['endpoint_class'], 'turns', s['turns'], 'calls', len(s['api_calls']),
              'actual $%.2f' % s['actual_usd_at_published_rates'], 'forwards', len(s['forward_requests']),
              'cells', len(s['kernel_cells']))
    print('conservative charged $%.2f' % ledger['charged_usd'], 'warnings', ledger.get('warnings', []))


if __name__ == '__main__':
    main(sys.argv[1], sys.argv[2])
