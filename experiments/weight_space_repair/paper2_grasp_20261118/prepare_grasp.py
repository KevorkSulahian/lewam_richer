"""Prepare the Paper 2 grasp sessions (G): prompt, held-out catalog and SETUP_G.json (local, $0, no API).

Prompt = the pilot rich_E prompt with only these changes (each listed in GRASP_SESSIONS_SPEC.md):
  budgets (24 turns, 20 code runs, 40 episode units, 24 snapshot units), the grasp measures in every rollout result,
  a WHAT IS KNOWN section with the measured failure split, the held-out check, the acceptance rule and REVERT.
Held-out starts: regression dev starts 104-127 (env 814160000+i, flow 914160000+i); never listed in the prompt,
used only by the harness in fixed order.

Usage (from lewam/): prepare_grasp.py OUT_DIR
"""
import hashlib
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
CORE = HERE.parent / 'paper2_core_20261113'
ART = HERE.parents[2].parent / 'artifacts/research_v2'
DEV_STARTS = ART / 'paper2_regression_dev_20261116_v1/dev_starts'
HELDOUT = list(range(104, 128))
SESSIONS = ['G1', 'G2', 'G3']
BUDGETS = dict(max_api_calls=24, kernel_cells=20, episode_units=40, snapshot_units=24, reserved_units=8,
               min_validation_cases=4, heldout_checks=2, heldout_block=8, cell_seconds=300, kernel_memory_gib=8,
               episode_seconds=180)

KNOWN = (
    'WHAT IS KNOWN ABOUT THE FAILURES. Measured on 500 evaluation-like starts that you will not see: the unedited '
    'policy succeeds in 71.8%. In 74% of its failures it never lifts the nut (the nut never rises 2 cm). In those '
    'episodes the gripper first closes a median 2.5 cm from the nut handle, against 1.3 cm in successful episodes. '
    'Once the nut is lifted, 90.7% of episodes succeed. Every rollout result now reports, for each model and case: '
    '"lifted", "close_distance_cm" (end-effector to nut-handle distance when the gripper is first commanded to close; '
    'the minimum distance if it never closes) and "min_handle_distance_cm".\n\n'
    'HELD-OUT CHECK. Reply with exactly one ```forward block containing {"kind": "heldout_check"} to run your current '
    'edit and the unedited weights, paired with the same flow-noise seeds, on 8 initial states chosen by the harness '
    'that you cannot choose or inspect. You get each model\'s success, lifted and distances per state and the paired '
    'counts; no traces. You can do this at most 2 times (16 different states in all); it does not use the episode or '
    'snapshot budgets.\n\n')


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def main(out):
    out = Path(out); out.mkdir(parents=True, exist_ok=False)
    setup = json.loads((CORE / 'rendered_prompts/SETUP.json').read_text())
    rich = setup['sessions']['rich_E']
    if sha(rich['prompt']) != rich['prompt_sha256']:
        raise ValueError('pilot prompt changed')
    text = Path(rich['prompt']).read_text()
    subs = [
        ('a budget of 16 episode units and 16 snapshot units', 'a budget of 40 episode units and 24 snapshot units'),
        ('You may run code up to 10 times.', 'You may run code up to 20 times.'),
        ('there are at most 12 turns', 'there are at most 24 turns'),
        ('Each rollout also returns descriptive simulator measurements',
         'Each rollout also returns the grasp measures described under WHAT IS KNOWN and descriptive simulator measurements'),
        ('An edit is accepted only if this exact edit has been run with "model": "both" on at least 4 different practice rollout states.',
         'An edit is accepted only if this exact edit has been run with "model": "both" on at least 4 different practice '
         'rollout states and has had at least one held-out check. In your final reply you may instead submit the '
         'unedited weights by including a line containing only REVERT.'),
        ('HOW TO WORK.', KNOWN + 'HOW TO WORK.'),
    ]
    for a, b in subs:
        if text.count(a) != 1:
            raise ValueError(f'anchor not unique: {a[:40]}')
        text = text.replace(a, b)
    prompt = out / 'G_prompt.txt'; prompt.write_text(text)
    catalog = {}
    for i in HELDOUT:
        d = DEV_STARTS / f'{i:03d}'
        case = json.loads((d / 'case.json').read_text())
        catalog[f'H{i:03d}'] = dict(kind='rollout', partition='practice', case=case, state=str(d / 'state.npy'),
                                    xml=str(d / 'model.xml'), state_file_sha256=sha(d / 'state.npy'),
                                    xml_file_sha256=sha(d / 'model.xml'), note='held-out; harness-only')
    held = out / 'heldout_catalog_private.json'; held.write_text(json.dumps(catalog, indent=1))
    g = dict(status='prepared_not_authorized', base_setup=str(CORE / 'rendered_prompts/SETUP.json'),
             base_setup_sha256=sha(CORE / 'rendered_prompts/SETUP.json'), config=setup['config'],
             config_sha256=setup['config_sha256'], dataset=setup['dataset'], dataset_sha256=setup['dataset_sha256'],
             support=setup['support'], limits=setup['limits'], budgets=BUDGETS,
             heldout_catalog=str(held), heldout_catalog_sha256=sha(held), heldout_ids=[f'H{i:03d}' for i in HELDOUT],
             sessions={s: dict(arm='G', source='rich', checkpoint=rich['checkpoint'],
                               checkpoint_sha256=rich['checkpoint_sha256'], catalog=rich['catalog'],
                               catalog_sha256=rich['catalog_sha256'], prompt=str(prompt),
                               prompt_sha256=sha(prompt), prompt_bytes=len(text.encode())) for s in SESSIONS},
             prompt_changes=[a for a, _ in subs])
    (out / 'SETUP_G.json').write_text(json.dumps(g, indent=1) + '\n')
    print(json.dumps(dict(prompt_bytes=len(text.encode()), heldout=len(catalog), setup_sha256=sha(out / 'SETUP_G.json'))))


if __name__ == '__main__':
    main(sys.argv[1])
