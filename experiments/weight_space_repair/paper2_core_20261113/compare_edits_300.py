"""Secondary paired comparisons on all 300 starts (local, $0): each LLM edit vs its norm-matched random control B0
(pre-specified: 'each edit vs its B0 control'), and F vs E replicate pairs (descriptive). Exact McNemar on shared starts.

Usage (from lewam/): compare_edits_300.py EVAL_DIR OUTPUT_JSON
"""
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from analyze_panel import mcnemar_exact  # noqa: E402

EDITS = ['original_E', 'rich_E', 'rich_E_r2', 'rich_E_r3', 'rich_F', 'rich_F_r2', 'rich_F_r3']
PAIRS = [('rich_F', 'rich_E'), ('rich_F_r2', 'rich_E_r2'), ('rich_F_r3', 'rich_E_r3')]


def paired(by, x, y):
    shared = sorted(set(by[x]) & set(by[y]))
    b = sum(by[x][i] and not by[y][i] for i in shared)
    c = sum(by[y][i] and not by[x][i] for i in shared)
    return dict(x=x, y=y, n=len(shared), x_only=b, y_only=c, diff=(b - c) / len(shared), mcnemar_p=mcnemar_exact(b, c))


def main(eval_dir, output):
    by = {}
    for line in (Path(eval_dir) / 'rows.jsonl').read_text().splitlines():
        r = json.loads(line)
        if r['index'] <= 299:
            by.setdefault(r['endpoint'], {})[r['index']] = bool(r['success'])
    out = dict(indices=[0, 299], edit_vs_B0=[paired(by, e, f'{e}_B0') for e in EDITS],
               F_vs_E=[paired(by, f, e) for f, e in PAIRS],
               note='7 edit-vs-B0 tests; Holm correction applied below. F vs E is descriptive (n = 3 pairs).')
    ps = sorted((c['mcnemar_p'], k) for k, c in enumerate(out['edit_vs_B0']))
    running = 0
    for rank, (p, k) in enumerate(ps):
        running = max(running, min(1, p * (len(ps) - rank)))
        out['edit_vs_B0'][k]['holm_p'] = running
    Path(output).write_text(json.dumps(out, indent=1) + '\n')
    for c in out['edit_vs_B0'] + out['F_vs_E']:
        print(f"{c['x']:12s} vs {c['y']:15s} n={c['n']} +{c['x_only']}/-{c['y_only']} diff={c['diff']*100:+.1f}pp "
              f"p={c['mcnemar_p']:.3g}" + (f" holm={c['holm_p']:.3g}" if 'holm_p' in c else ''))


if __name__ == '__main__':
    main(sys.argv[1], sys.argv[2])
