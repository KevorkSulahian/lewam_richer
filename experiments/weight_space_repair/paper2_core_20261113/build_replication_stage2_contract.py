"""Extend the frozen replication panel contract to panel starts 100-299 (local, $0).

Usage (from lewam/, PYTHONPATH=.:experiments/weight_space_repair):
  build_replication_stage2_contract.py REPLICATION_CONTRACT OUT_JSON
Same endpoints, patches, controls and seeds as the replication contract; only the start range changes, mirroring
stage 2 of STAGED_EVAL_PLAN.md. Runs in the same output directory, so no episode is repeated.
"""
import json
import sys
from pathlib import Path

from weight_space_repair.checkpoints import sha256_file

HERE = Path(__file__).resolve().parent


def build(parent):
    base = json.loads(Path(parent).read_text())
    hashes = dict(base['hashes'])
    for p in (HERE / 'eval_panel.py', HERE / 'analyze_panel.py'):
        hashes[str(p)] = sha256_file(p)
    return dict(base, name='paper2_panel_K_replication_stage2', indices=[100, 299], parent_contract=str(parent),
                parent_contract_sha256=sha256_file(parent), stage=2, hashes=hashes,
                plan=str(HERE / 'STAGED_EVAL_PLAN.md'))


if __name__ == '__main__':
    Path(sys.argv[2]).write_text(json.dumps(build(sys.argv[1]), indent=1) + '\n')
