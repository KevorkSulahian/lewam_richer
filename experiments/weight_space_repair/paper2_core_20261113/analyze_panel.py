"""Analyse panel-K rows (written before any outcome was read; local, zero paid).

Usage (from lewam/): analyze_panel.py CONTRACT_JSON EVAL_DIR OUTPUT_JSON

Per endpoint: success rate with Wilson 95% CI over panel starts (error/timeout rows = failure, counted).
Paired vs A of the same source on starts both evaluated: repairs b (A fail, X success), regressions c,
difference (b-c)/n, exact two-sided McNemar p. Submitted edits are also compared with their B controls and with
the C/D replicas of the same source. Partial panels are labelled partial; no claim is made from them.
"""
import json
import math
import sys
from pathlib import Path


def wilson(k, n, z=1.96):
    if n == 0:
        return None
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return [c - h, c + h]


def mcnemar_exact(b, c):
    n = b + c
    if n == 0:
        return 1.0
    tail = sum(math.comb(n, i) for i in range(0, min(b, c) + 1)) / 2 ** n
    return min(1.0, 2 * tail)


def main(contract, eval_dir, output):
    contract = json.loads(Path(contract).read_text())
    rows = [json.loads(l) for l in (Path(eval_dir) / 'rows.jsonl').read_text().splitlines()]
    labels = {e['label'] for e in contract['endpoints']}
    first, last = contract.get('indices', [0, 10 ** 9])
    rows = [r for r in rows if r['endpoint'] in labels and first <= r['index'] <= last]  # this stage only
    by = {}
    for r in rows:
        by.setdefault(r['endpoint'], {})[r['index']] = bool(r['success'])
    errors = sum(r['success'] is None for r in rows)
    marker = f"completion_{contract['name']}.json" if 'indices' in contract else 'completion.json'
    out = dict(contract=contract['name'], indices=contract.get('indices'), complete=(Path(eval_dir) / marker).exists(), rows=len(rows), error_rows=errors, endpoints={})
    for e in contract['endpoints']:
        res = by.get(e['label'], {})
        k, n = sum(res.values()), len(res)
        row = dict(arm=e['arm'], source=e['source'], n=n, successes=k, rate=k / n if n else None, wilson95=wilson(k, n))
        base = by.get(f'A_{e["source"]}', {})
        if e['arm'] != 'A':
            shared = sorted(set(res) & set(base))
            b = sum(res[i] and not base[i] for i in shared)
            c = sum(base[i] and not res[i] for i in shared)
            row['vs_A'] = dict(n=len(shared), repairs=b, regressions=c,
                               diff=(b - c) / len(shared) if shared else None, mcnemar_p=mcnemar_exact(b, c))
        out['endpoints'][e['label']] = row
    for e in contract['endpoints']:
        if e['arm'] in ('E', 'F'):
            ctrl = [out['endpoints'][f'{e["label"]}_B{k}'] for k in range(3) if f'{e["label"]}_B{k}' in out['endpoints']]
            out['endpoints'][e['label']]['B_rates'] = [c['rate'] for c in ctrl]
            for arm in ('C', 'D'):
                out['endpoints'][e['label']][f'{arm}_rates'] = [v['rate'] for v in out['endpoints'].values()
                                                                  if v['arm'] == arm and v['source'] == e['source']]
    Path(output).write_text(json.dumps(out, indent=1) + '\n')
    for label, r in out['endpoints'].items():
        print(f'{label:22s} n={r["n"]:3d} rate={r["rate"] if r["rate"] is None else round(r["rate"], 3)}',
              r.get('vs_A') and 'vs A: +%d -%d p=%.3g' % (r['vs_A']['repairs'], r['vs_A']['regressions'], r['vs_A']['mcnemar_p']) or '')


if __name__ == '__main__':
    main(*sys.argv[1:4])
