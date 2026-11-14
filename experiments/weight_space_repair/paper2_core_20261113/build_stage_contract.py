"""Derive a nested-stage contract from the frozen full panel-K contract (STAGED_EVAL_PLAN.md; local, zero paid).

Usage (from lewam/): build_stage_contract.py FULL_CONTRACT STAGE OUT_JSON   (STAGE in 1, 2, 3)
Stages extend each other on the same output directory; no endpoint, patch or start differs from the full contract.
"""
import json
import sys
from pathlib import Path

from weight_space_repair.checkpoints import sha256_file

HERE = Path(__file__).resolve().parent
STAGE1_LABELS = ['A_original', 'A_rich', 'original_E', 'rich_E', 'rich_F', 'original_E_B0', 'rich_E_B0', 'rich_F_B0',
                 'C_original_r0', 'C_rich_r0', 'D_original_s0', 'D_rich_s0']
STAGES = {1: dict(labels=STAGE1_LABELS, indices=[0, 99]),
          2: dict(labels=STAGE1_LABELS, indices=[100, 299]),
          3: dict(labels=None, indices=[0, 299])}  # None: every full-contract endpoint not in stage 1


def build(full_path, stage):
    full = json.loads(Path(full_path).read_text())
    spec = STAGES[stage]
    labels = spec['labels'] or [e['label'] for e in full['endpoints'] if e['label'] not in STAGE1_LABELS]
    by = {e['label']: e for e in full['endpoints']}
    missing = [l for l in labels if l not in by]
    if missing:
        raise ValueError(f'labels not in full contract: {missing}')
    contract = dict(full, name=f'paper2_panel_K_stage{stage}', indices=spec['indices'],
                    endpoints=[by[l] for l in labels], parent_contract=str(full_path),
                    parent_contract_sha256=sha256_file(full_path), stage=stage, plan=str(HERE / 'STAGED_EVAL_PLAN.md'))
    hashes = dict(full['hashes'])
    for p in (HERE / 'eval_panel.py', HERE / 'analyze_panel.py'):
        hashes[str(p)] = sha256_file(p)
    contract['hashes'] = hashes
    return contract


if __name__ == '__main__':
    Path(sys.argv[3]).write_text(json.dumps(build(sys.argv[1], int(sys.argv[2])), indent=1) + '\n')
