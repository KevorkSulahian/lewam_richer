"""Post-hoc (exploratory) analysis: how often does a NULL edit look like a practice-state gain?

Uses committed-contract panel rows only (local, $0). For each norm-matched random control (arm B, a null edit
by construction) and each LLM edit, draw practice-sized sets of panel starts and count how often the paired
check shows the pilot's patterns: (a) >= +2 net successes out of 6 (rich_E: 1/6 -> 3/6), (b) >= +1 net with
no regression (rich_F: 2/6 -> 3/6). Two draw rules: uniform 6 starts, and failure-enriched sets matching the
practice composition (5 or 4 A-failures + 1 or 2 A-successes). Exact enumeration via hypergeometric sums.

Usage (from lewam/): practice_null.py CONTRACT EVAL_DIR OUTPUT_JSON
"""
import itertools
import json
import math
import sys
from pathlib import Path


def counts(x, a):
    """Paired categories for starts both evaluated: rep (A fail, X ok), reg (A ok, X fail), af/as A fail/ok totals."""
    shared = sorted(set(x) & set(a))
    rep = sum(x[i] and not a[i] for i in shared); reg = sum(a[i] and not x[i] for i in shared)
    af = sum(not a[i] for i in shared); as_ = len(shared) - af
    return dict(n=len(shared), rep=rep, reg=reg, af=af, as_=as_)


def prob(c, n_fail, n_succ, pattern):
    """P(pattern) for a set drawn uniformly with n_fail A-failure starts and n_succ A-success starts."""
    tot = math.comb(c['af'], n_fail) * math.comb(c['as_'], n_succ)
    good = 0
    for r, g in itertools.product(range(n_fail + 1), range(n_succ + 1)):
        w = math.comb(c['rep'], r) * math.comb(c['af'] - c['rep'], n_fail - r) * \
            math.comb(c['reg'], g) * math.comb(c['as_'] - c['reg'], n_succ - g)
        if w and pattern(r, g):
            good += w
    return good / tot


PATTERNS = {'net_ge_2': lambda r, g: r - g >= 2, 'net_ge_1_no_regression': lambda r, g: r - g >= 1 and g == 0}


def main(contract, eval_dir, output):
    contract = json.loads(Path(contract).read_text())
    first, last = contract['indices']
    by = {}
    for line in (Path(eval_dir) / 'rows.jsonl').read_text().splitlines():
        r = json.loads(line)
        if first <= r['index'] <= last and r['success'] is not None:
            by.setdefault(r['endpoint'], {})[r['index']] = bool(r['success'])
    out = dict(status='post_hoc_exploratory', contract=contract['name'], indices=[first, last], endpoints={})
    for e in contract['endpoints']:
        if e['arm'] not in ('B', 'E', 'F'):
            continue
        c = counts(by[e['label']], by[f'A_{e["source"]}'])
        row = dict(arm=e['arm'], **c)
        n6 = c['af'] + c['as_']
        for name, pat in PATTERNS.items():
            uni = sum(prob(c, k, 6 - k, pat) * math.comb(c['af'], k) * math.comb(c['as_'], 6 - k)
                      for k in range(7)) / math.comb(n6, 6)
            row[name] = dict(uniform_6=uni, fail5_succ1=prob(c, 5, 1, pat), fail4_succ2=prob(c, 4, 2, pat))
        out['endpoints'][e['label']] = row
    Path(output).write_text(json.dumps(out, indent=1) + '\n')
    for k, v in out['endpoints'].items():
        print(f"{k:16s} +{v['rep']}/-{v['reg']}  P(net>=2|5F1S)={v['net_ge_2']['fail5_succ1']:.3f}  "
              f"P(net>=1,no reg|4F2S)={v['net_ge_1_no_regression']['fail4_succ2']:.3f}  "
              f"uniform: {v['net_ge_2']['uniform_6']:.3f} / {v['net_ge_1_no_regression']['uniform_6']:.3f}")


if __name__ == '__main__':
    main(*sys.argv[1:4])
