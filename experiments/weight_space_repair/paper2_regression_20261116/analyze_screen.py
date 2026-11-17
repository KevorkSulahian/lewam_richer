"""Apply SCREEN_RULE.md to the head-screen rows (local, $0). Usage: analyze_screen.py ROWS_JSONL OUT_JSON"""
import json
import sys
from pathlib import Path

import numpy as np


def main(rows_path, out):
    by = {}
    for line in Path(rows_path).read_text().splitlines():
        r = json.loads(line)
        by.setdefault(r['spec'], {})[r['index']] = r
    base = by['base']
    res = {}
    for spec, eps in by.items():
        idx = sorted(set(eps) & set(base))
        ok = [i for i in idx if eps[i]['success'] is not None and base[i]['success'] is not None]
        diff = np.array([eps[i]['dist_at_close'] - base[i]['dist_at_close'] for i in ok])
        res[spec] = dict(n=len(ok), success=sum(eps[i]['success'] for i in ok), lifted=sum(eps[i]['lifted'] for i in ok),
                         dist_at_close_median=float(np.median([eps[i]['dist_at_close'] for i in ok])),
                         paired_diff_median=float(np.median(diff)), paired_diff_mean=float(diff.mean()))
    b = res['base']
    cands = [s for s, r in res.items() if s != 'base' and r['paired_diff_median'] < 0
             and r['lifted'] >= b['lifted'] - 1 and r['success'] >= b['success'] - 2]
    cands.sort(key=lambda s: res[s]['paired_diff_mean'])
    heads, ranked = set(), []
    for s in cands:  # distinct heads, better direction only (first in ranking)
        head = s.rsplit('x', 1)[0]
        if head not in heads:
            heads.add(head); ranked.append(s)
    out_d = dict(base=b, variants=res, candidates=cands, ranked_distinct=ranked)
    Path(out).write_text(json.dumps(out_d, indent=1) + '\n')
    print('base', b)
    for s in sorted(res, key=lambda s: res[s]['paired_diff_mean']):
        r = res[s]
        print(f"{s:8s} succ {r['success']:2d} lift {r['lifted']:2d} close-dist med {100*r['dist_at_close_median']:.2f}cm "
              f"paired diff med {100*r['paired_diff_median']:+.2f} mean {100*r['paired_diff_mean']:+.2f}" + ('  CAND' if s in cands else ''))
    print('ranked distinct heads:', ranked)


if __name__ == '__main__':
    main(*sys.argv[1:3])
