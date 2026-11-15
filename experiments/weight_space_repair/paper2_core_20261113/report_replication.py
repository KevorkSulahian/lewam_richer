"""Read back the finished replication sessions (no new runs): practice before/after on the editor's last
edited-vs-original rollout, plus spend. Reuses report_pilot.session_summary unchanged.

Usage (from lewam/, PYTHONPATH=.:experiments/weight_space_repair): report_replication.py RUN_DIR OUTPUT_JSON
"""
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from report_pilot import session_summary  # noqa: E402
from weight_space_repair.checkpoints import sha256_file  # noqa: E402


def practice(summary):
    rows = [f for f in summary['forward_requests'] if f.get('outcomes') and f.get('candidate_sha256')]
    if not rows:
        return None
    last = rows[-1]
    cases = sorted(last['outcomes'])
    orig = [bool(last['outcomes'][c]['original']['success']) for c in cases]
    edit = [bool(last['outcomes'][c]['edited']['success']) for c in cases]
    return dict(request_id=last['request_id'], n=len(cases), original=sum(orig), edited=sum(edit),
                repairs=sum(e and not o for o, e in zip(orig, edit)),
                regressions=sum(o and not e for o, e in zip(orig, edit)))


def main(run, output):
    run = Path(run)
    auth = json.loads((HERE / 'REPLICATION_AUTHORIZATION.json').read_text())
    completion = json.loads((run / 'completion.json').read_text())
    sessions = {}
    for name in auth['order']:
        s = session_summary(run / name)
        sessions[name] = dict(recipe=auth['sessions'][name], endpoint=s['endpoint'], completion=s['completion'],
                              api_calls=len(s['api_calls']), actual_usd=s['actual_usd_at_published_rates'],
                              refusals=s['refusals'], kernel_refusals=s['kernel_refusals'], practice=practice(s))
    out = dict(run=str(run), completion_sha256=sha256_file(run / 'completion.json'),
               conservative_charged_usd=completion['aggregate_charged_usd'], warnings=completion['warnings'],
               sessions=sessions, interpretation='practice outcomes only; independent evaluation is the panel')
    Path(output).write_text(json.dumps(out, indent=1, sort_keys=True) + '\n')
    for n, s in sessions.items():
        print(n, s['practice'], 'actual $%.2f' % s['actual_usd'])


if __name__ == '__main__':
    main(sys.argv[1], sys.argv[2])
