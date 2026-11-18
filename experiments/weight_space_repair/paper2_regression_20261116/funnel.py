"""Two-stage scores per endpoint: lift rate, success given lift, post-lift failure classes (local, $0).
Reads failure_modes*.json (saved-trace classifications). Usage: funnel.py OUT_JSON IN_JSON [IN_JSON ...]"""
import json
import sys
from pathlib import Path


def main(out, *inputs):
    rows = {}
    for f in inputs:
        for key, v in json.loads(Path(f).read_text())['endpoints'].items():
            eps = list(v['episodes'].values()); n = len(eps)
            lifted = [e for e in eps if e['ever_lifted']]
            s = sum(e['success'] for e in eps); sl = sum(e['success'] for e in lifted)
            rows[key] = dict(n=n, success=s, lifted=len(lifted), success_given_lift=sl,
                             never_lifted=n - len(lifted),
                             post_lift={m: sum(e['mode'] == m for e in lifted)
                                        for m in ('dropped', 'tipped', 'over_peg', 'held_misaligned')})
    Path(out).write_text(json.dumps(rows, indent=1) + '\n')
    for k, r in rows.items():
        print(f"{k.split('_eval')[0][-7:]} {k.split(':')[1]:15s} succ {100*r['success']/r['n']:5.1f}  lift {100*r['lifted']/r['n']:5.1f}  "
              f"succ|lift {100*r['success_given_lift']/r['lifted']:5.1f}  post {r['post_lift']}")


if __name__ == '__main__':
    main(*sys.argv[1:])
