"""Primary all-300-start analysis (STAGED_EVAL_PLAN.md update 2026-11-15; local, $0).

Usage (from lewam/, PYTHONPATH=.:experiments/weight_space_repair): analyze_panel_300.py EVAL_DIR OUTPUT_JSON
Combines the stage-1, stage-2, replication and replication-stage-2 contracts (same endpoints, patches, seeds) into one
endpoint list on starts 0-299 and runs the unchanged analyze_panel.main. Completeness is the presence of all four
contracts' completion markers; no marker is written here.
"""
import json
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import analyze_panel  # noqa: E402

PARTS = {'PANEL_K_EVAL_CONTRACT_stage1.json': 'paper2_panel_K_stage1',
         'PANEL_K_EVAL_CONTRACT_stage2.json': 'paper2_panel_K_stage2',
         'PANEL_K_EVAL_CONTRACT_replication.json': 'paper2_panel_K_replication',
         'PANEL_K_EVAL_CONTRACT_replication_stage2.json': 'paper2_panel_K_replication_stage2'}


def main(eval_dir, output):
    eval_dir = Path(eval_dir)
    endpoints, seen = [], set()
    for f in PARTS:
        for e in json.loads((HERE / f).read_text())['endpoints']:
            if e['label'] not in seen:
                seen.add(e['label']); endpoints.append(e)
    markers = {n: (eval_dir / f'completion_{n}.json').exists() for n in PARTS.values()}
    contract = dict(name='paper2_panel_K_all300', indices=[0, 299], endpoints=endpoints)
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / 'contract.json'
        path.write_text(json.dumps(contract))
        analyze_panel.main(path, eval_dir, output)
    out = json.loads(Path(output).read_text())
    out['complete'] = all(markers.values())
    out['completion_markers'] = markers
    out['note'] = ('A_original start 163 was interrupted by the 2026-11-14 pause and never rerun (rule); '
                   'original-source paired comparisons use the 299 shared starts')
    Path(output).write_text(json.dumps(out, indent=1) + '\n')


if __name__ == '__main__':
    main(sys.argv[1], sys.argv[2])
