"""Build the frozen panel-K evaluation contract (no outcomes; local, zero paid).

Usage (from lewam/): build_contract.py PILOT_RUN ARM_B_DIR ARMS_CD_DIR OUT_JSON

Endpoint order (fixed; if the evaluation is interrupted, earlier endpoints are complete first):
  A (unedited source) x2, submitted E/F edits, B (3 random controls per edit), C (3 per source), D (3 per source).
Unchanged E/F endpoints are identical to A and are not re-evaluated (recorded as alias_of).
"""
import json
import sys
from pathlib import Path

from weight_space_repair.checkpoints import sha256_file

HERE = Path(__file__).resolve().parent
ART = HERE.parents[2].parent / 'artifacts/research_v2'
D_LIMITS = dict(max_changed_parameters=1778119, max_fraction=1.0, max_abs_delta=5.0, max_l2_delta=53.0)
EPISODE_SECONDS = 180


def main(pilot, arm_b, arms_cd, out):
    pilot, arm_b, arms_cd = Path(pilot), Path(arm_b), Path(arms_cd)
    setup = json.loads((HERE / 'rendered_prompts/SETUP.json').read_text())
    if json.loads((arms_cd / 'completion.json').read_text())['status'] != 'complete':
        raise ValueError('arms C/D incomplete')
    cd = json.loads((arms_cd / 'results.json').read_text())
    src = {s: setup['sessions'][f'{s}_E'] for s in ('original', 'rich')}
    endpoints, aliases, hashes = [], {}, {}

    def add(label, source, arm, patch=None, limits=None):
        e = dict(label=label, source=source, arm=arm, checkpoint=src[source]['checkpoint'],
                 checkpoint_sha256=src[source]['checkpoint_sha256'], patch=patch and str(patch))
        if limits:
            e['limits'] = limits
        if patch:
            for f in ('manifest.json', 'patch.pt'):
                hashes[str(Path(patch) / f)] = sha256_file(Path(patch) / f)
        endpoints.append(e)

    for s in ('original', 'rich'):
        add(f'A_{s}', s, 'A')
    edited = []
    for name in ('original_E', 'original_F', 'rich_E', 'rich_F'):
        source, condition = name.split('_')
        endpoint = json.loads((pilot / name / 'session/endpoint.json').read_text())
        if endpoint['endpoint_class'] == 'valid_edited':
            completion = json.loads((pilot / name / 'session/completion.json').read_text())
            add(name, source, condition, completion['patch'])
            edited.append((name, source))
        else:
            aliases[name] = dict(endpoint_class=endpoint['endpoint_class'], alias_of=f'A_{source}')
    for name, source in edited:
        for k in range(3):
            add(f'{name}_B{k}', source, 'B', arm_b / f'{name}_B{k}')
    for s in ('original', 'rich'):
        for r in range(3):
            add(f'C_{s}_r{r}', s, 'C', arms_cd / s / f'C_r{r}')
    for s in ('original', 'rich'):
        for row in cd[s]['D']:
            if row['status'] == 'exported':
                add(f'D_{s}_s{row["seed"]}', s, 'D', arms_cd / s / f'D_s{row["seed"]}', D_LIMITS)
            else:
                aliases[f'D_{s}_s{row["seed"]}'] = dict(status=row['status'])
    for p in (HERE / 'PANEL_K.json', HERE / 'eval_panel.py', Path(setup['config']), pilot / 'completion.json',
              arms_cd / 'results.json'):
        hashes[str(p)] = sha256_file(p)
    contract = dict(
        status='frozen_before_panel_outcomes', name='paper2_panel_K_eval_v1', panel=str(HERE / 'PANEL_K.json'),
        config=setup['config'], dataset=setup['dataset'], support=setup['support'], limits=setup['limits'],
        episode_seconds=EPISODE_SECONDS, endpoints=endpoints, not_evaluated=aliases, hashes=hashes,
        primary_comparisons=['each submitted E/F edit vs A of its source (paired, McNemar)',
                             'each submitted edit vs its 3 B controls', 'E/F vs C and D per source'],
        rules='each episode once; no endpoint revised after its outcomes; failures recorded, never rerun',
        paid_usd=0)
    Path(out).write_text(json.dumps(contract, indent=1) + '\n')
    print(len(endpoints), 'endpoints;', len(endpoints) * 300, 'episodes; not evaluated:', aliases)


if __name__ == '__main__':
    main(*sys.argv[1:5])
