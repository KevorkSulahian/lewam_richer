"""Panel L for regression repair (REGRESSION_REPAIR_PLAN.md; local, $0).

  build_panel_L.py freeze OUT_JSON
      500 fresh starts: env 815160000+i, flow 915160000+i, horizon 400; verified disjoint from the H/C/D/V/T registry,
      panel K, the dev range and every saved case.json seed.
  build_panel_L.py contract SELECTED_PATCH LABEL B0_DIR OUT_JSON
      Frozen evaluation contract for the unchanged eval_panel.py runner: A_rich, A_original, the selected closed-form
      edit (LABEL) and its norm-matched random control (seed 20261116000), on all 500 starts.
"""
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
CORE = HERE.parent / 'paper2_core_20261113'
sys.path.insert(0, str(CORE))
ENV_BASE, FLOW_BASE, N = 815160000, 915160000, 500
B0_SEED = 20261116000
ART = HERE.parents[3] / 'artifacts/research_v2'


def freeze(out):
    from weight_space_repair.research_partitions import registry
    planned = {r['environment_seed'] for r in registry()} | {r['flow_seed'] for r in registry()}
    used = set(range(813120000, 813120300)) | set(range(913120000, 913120300))  # panel K
    used |= set(range(814160000, 814160128)) | set(range(914160000, 914160128))  # dev
    for p in ART.rglob('case.json'):
        try:
            row = json.loads(p.read_text())
        except (ValueError, OSError):
            continue
        if isinstance(row, dict):
            used |= {row.get('environment_seed'), row.get('flow_seed')}
    rows = [dict(index=i, environment_seed=ENV_BASE + i, flow_seed=FLOW_BASE + i, horizon=400) for i in range(N)]
    seeds = {r['environment_seed'] for r in rows} | {r['flow_seed'] for r in rows}
    if seeds & (planned | used):
        raise ValueError('panel L overlaps an existing partition or saved case')
    Path(out).write_text(json.dumps(dict(
        status='frozen_before_any_panel_outcome', name='paper2_panel_L', records=rows,
        shared_by_sources=['original', 'rich'],
        disjoint_from=['H/C/D/V/T registry', 'panel K', 'regression dev 814160000-127', 'all saved case.json seeds'],
        power_note='Planning approximation: discordance about 0.19 gives 80% power for a paired difference of about '
                   '5.5 pp at n=500 (alpha 0.05, normal approximation).',
        stopping='fixed n; never extended after outcomes'), indent=1) + '\n')


def contract(patch, label, b0_dir, out):
    from eval_panel import random_control
    from weight_space_repair.checkpoints import sha256_file
    stage1 = json.loads((CORE / 'PANEL_K_EVAL_CONTRACT_stage1.json').read_text())
    by = {e['label']: e for e in stage1['endpoints']}
    rich, orig = by['A_rich'], by['A_original']
    if not (Path(b0_dir) / 'manifest.json').exists():
        random_control(rich['checkpoint'], rich['checkpoint_sha256'], patch, b0_dir, B0_SEED,
                       stage1['support'], stage1['limits'])

    def edit(lab, arm, p):
        return dict(label=lab, source='rich', arm=arm, checkpoint=rich['checkpoint'],
                    checkpoint_sha256=rich['checkpoint_sha256'], patch=str(p))
    endpoints = [dict(rich), dict(orig), edit(label, 'CF', patch), edit(f'{label}_B0', 'B', b0_dir)]
    panel = HERE / 'PANEL_L.json'
    hashes = {str(p): sha256_file(p) for p in (panel, CORE / 'eval_panel.py', CORE / 'analyze_panel.py',
                                                Path(stage1['config']), HERE / 'SELECTION_RULE.md',
                                                HERE / 'REGRESSION_REPAIR_PLAN.md')}
    for d in (patch, b0_dir):
        for f in ('manifest.json', 'patch.pt'):
            hashes[str(Path(d) / f)] = sha256_file(Path(d) / f)
    c = dict(status='frozen_before_panel_outcomes', name='paper2_panel_L_regression', panel=str(panel),
             config=stage1['config'], dataset=stage1['dataset'], support=stage1['support'], limits=stage1['limits'],
             episode_seconds=stage1['episode_seconds'], endpoints=endpoints, hashes=hashes,
             controls={f'{label}_B0': dict(seed=B0_SEED)},
             tests=['H1: CF vs A_rich (exact two-sided McNemar)', 'H2: CF vs CF_B0', 'Holm over H1, H2',
                    'H0-check: A_original vs A_rich', 'reported: gap recovered (CF - A_rich) / (A_original - A_rich)'],
             rules='each episode once; failures recorded, never rerun', paid_usd=0)
    Path(out).write_text(json.dumps(c, indent=1) + '\n')
    print(json.dumps([e['label'] for e in endpoints]))


if __name__ == '__main__':
    if sys.argv[1] == 'freeze':
        freeze(sys.argv[2])
    else:
        contract(*sys.argv[2:6])
