"""Frozen panel contract for the rich E/F replication sessions (local, $0; built before any of their outcomes).

Usage (from lewam/, native runtime, PYTHONPATH=.:experiments/weight_space_repair):
  build_replication_contract.py REPLICATION_RUN ARM_B_OUT OUT_JSON

Endpoints, fixed order: A_rich (rows reused from stage 1), then for each replication session in authorization order:
its submitted edit (if valid_edited) followed by one norm-matched random control B0 (seed 20261115000 + position).
Unchanged sessions are aliased to A_rich and not re-evaluated. Same panel starts as stage 1 (indices 0-99), same
eval_panel.py / analyze_panel.py hashes, same output directory so A_rich rows are reused, never rerun.
"""
import json
import sys
from pathlib import Path

from weight_space_repair.checkpoints import sha256_file

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from eval_panel import random_control  # noqa: E402

SEED_BASE = 20261115000


def main(run, arm_b, out):
    run, arm_b = Path(run), Path(arm_b)
    auth = json.loads((HERE / 'REPLICATION_AUTHORIZATION.json').read_text())
    if json.loads((run / 'completion.json').read_text())['status'] != 'replication_finished':
        raise ValueError('replication run not finished')
    stage1 = json.loads((HERE / 'PANEL_K_EVAL_CONTRACT_stage1.json').read_text())
    setup = json.loads((HERE / 'rendered_prompts/SETUP.json').read_text())
    rich = setup['sessions']['rich_E']
    a_rich = next(e for e in stage1['endpoints'] if e['label'] == 'A_rich')
    endpoints, aliases, hashes, controls = [a_rich], {}, {}, {}

    def add(label, arm, patch):
        endpoints.append(dict(label=label, source='rich', arm=arm, checkpoint=rich['checkpoint'],
                              checkpoint_sha256=rich['checkpoint_sha256'], patch=str(patch)))
        for f in ('manifest.json', 'patch.pt'):
            hashes[str(Path(patch) / f)] = sha256_file(Path(patch) / f)

    for k, name in enumerate(auth['order']):
        arm = auth['sessions'][name].split('_')[1]
        ep_file = run / name / 'session/endpoint.json'
        endpoint = json.loads(ep_file.read_text())['endpoint_class'] if ep_file.exists() else 'missing'
        if endpoint != 'valid_edited':
            aliases[name] = dict(endpoint_class=endpoint, alias_of='A_rich')
            continue
        patch = json.loads((run / name / 'session/completion.json').read_text())['patch']
        add(name, arm, patch)
        b_dir = arm_b / f'{name}_B0'
        if not (b_dir / 'manifest.json').exists():
            stats = random_control(rich['checkpoint'], rich['checkpoint_sha256'], patch, b_dir, SEED_BASE + k,
                                   setup['support'], setup['limits'])['stats']
            controls[f'{name}_B0'] = dict(seed=SEED_BASE + k, stats=stats)
        add(f'{name}_B0', 'B', b_dir)
    for p in (Path(stage1['panel']), HERE / 'eval_panel.py', HERE / 'analyze_panel.py', Path(stage1['config']),
              run / 'completion.json', HERE / 'REPLICATION_AUTHORIZATION.json'):
        hashes[str(p)] = sha256_file(p)
    contract = dict(status='frozen_before_panel_outcomes', name='paper2_panel_K_replication',
                    indices=[0, 99], panel=stage1['panel'], config=stage1['config'], dataset=stage1['dataset'],
                    support=stage1['support'], limits=stage1['limits'], episode_seconds=stage1['episode_seconds'],
                    endpoints=endpoints, not_evaluated=aliases, controls=controls, hashes=hashes,
                    primary_comparisons=['each replication edit vs A_rich (paired, exact McNemar)',
                                         'each edit vs its B0 control',
                                         'pooled over 3 sessions per cell with pilot rich_E/rich_F (descriptive)'],
                    rules='each episode once; A_rich rows reused from stage 1; failures recorded, never rerun',
                    paid_usd=0)
    Path(out).write_text(json.dumps(contract, indent=1) + '\n')
    print(json.dumps(dict(endpoints=[e['label'] for e in endpoints], not_evaluated=aliases), indent=1))


if __name__ == '__main__':
    main(*sys.argv[1:4])
