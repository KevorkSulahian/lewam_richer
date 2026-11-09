"""Evaluate only completed natural submissions on the previously locked panel.

Preparation is separate from execution. Never reads evaluation outcomes to select
an edit, accepts an unfinished session, or resumes an existing evaluation output.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import subprocess
import sys

from .checkpoints import sha256_file
from .wsp_io import atomic_json
from .wsp_store import PatchLimits, WeightStore, patch_identity


def prepare(pilot, output):
    pilot, output = Path(pilot), Path(output)
    # Whole pilot must have stopped before any held-out outcome is opened.
    if not any((pilot/name).exists() for name in ('completion.json','infrastructure_stop.json','budget_stop.json')):
        raise ValueError('live pilot is not terminal; evaluation remains sealed')
    intent = json.loads((pilot/'intent.json').read_text())
    c = intent.get('contract', intent)
    panel = c['post_submission_pilot_evaluation']
    setup = Path(c['setup_root'])
    profiles = json.loads((setup/'profiles_private.json').read_text())
    setup_c = json.loads((setup/'SETUP_CONTRACT.json').read_text())
    output.mkdir(parents=True, exist_ok=False)
    jobs, skipped = [], []
    for label in ('X', 'Y'):
        root = pilot/f'repair_{label}'
        if not (root/'result.json').exists():
            skipped.append(dict(profile=label, reason='session not started')); continue
        result = json.loads((root/'result.json').read_text())
        if result['status'] != 'submitted':
            skipped.append(dict(profile=label, reason=result)); continue
        final = json.loads((root/'session/completion.json').read_text())
        patch = Path(result['patch'])
        if (sha256_file(patch/'manifest.json') != final['patch_manifest_sha256']
                or patch_identity(patch) != final['candidate_sha256']
                or result['patch_identity'] != final['candidate_sha256']):
            raise ValueError('final patch binding changed')
        profile = profiles[label]
        planned = next(s['limits'] for s in c['sessions'] if s['session_id'] == f'repair_{label}')
        dispatches = [json.loads(p.read_text()) for p in (root/'forward_requests').glob('*.json')]
        validated = sum(len(r['request']['case_ids']) for r in dispatches
            if r.get('status')=='complete' and r.get('kind')=='rollout'
            and r.get('candidate_sha256')==final['candidate_sha256']
            and r['request']['model'] in {'edited','both'})
        if validated < planned['minimum_native_validation_episodes'] or validated != final['edited_policy_validation_episodes']:
            raise ValueError('final current-patch native validation is not supported by dispatch receipts')
        limits = planned['patch_limits']
        store = WeightStore(Path(profile['checkpoint']), expected_sha256=profile['checkpoint_sha256'],
                            editable=profile['editable'], limits=PatchLimits(**limits))
        stats = store.import_patch(patch)
        if stats['changed_parameters'] == 0:
            skipped.append(dict(profile=label, reason='valid zero patch; no repair comparison')); continue
        edited = output/f'{label}_submitted.pt'
        store.materialize(edited)
        config, dataset = setup_c['config'], c['dataset']
        if sha256_file(config) != setup_c['config_sha256'] or sha256_file(dataset) != c['dataset_sha256']:
            raise ValueError('frozen native inputs changed')
        arms = dict(A=profile['checkpoint'], F=str(edited.resolve()))
        paths = [config, dataset, *arms.values(), *panel['exclusions']]
        contract = dict(stage='development', paid_cap_usd=0, config=config, dataset=dataset,
            arms=arms, source_checkpoint_sha256=profile['checkpoint_sha256'],
            hashes={p:sha256_file(p) for p in paths}, arm_budgets=dict(F=limits),
            environment_seeds=panel['environment_seeds'], flow_seeds=panel['flow_seeds'],
            excluded_initializations=panel['exclusions'], horizon=panel['horizon'],
            maximum_seconds=panel['maximum_seconds_per_model'],
            maximum_case_seconds=panel['maximum_case_seconds'],
            bootstrap_replicates=4000, bootstrap_seed=20261109,
            pilot_contract_sha256=sha256_file(pilot/'intent.json'),
            final_patch_identity=final['candidate_sha256'],
            interpretation='fixed exploratory eight-start endpoint; not full A-F confirmation')
        from .comparison import validate_contract
        path = output/f'{label}_contract.json'
        atomic_json(path, contract); validate_contract(contract, path)
        jobs.append(dict(profile=label, contract=str(path.resolve()), output=str((output/label).resolve())))
    atomic_json(output/'plan.json', dict(jobs=jobs, skipped=skipped, llm_calls=0, training_updates=0,
        paid_usd=0, pilot=str(pilot.resolve()), outcomes_used_for_selection=False))
    return jobs


def execute(output):
    output = Path(output)
    plan = json.loads((output/'plan.json').read_text())
    if (output/'execution_intent.json').exists():
        raise FileExistsError('evaluation already admitted; inspect receipts, never automatically repeat')
    atomic_json(output/'execution_intent.json', dict(status='dispatched', jobs=plan['jobs']))
    results = []
    for job in plan['jobs']:
        contract=json.loads(Path(job['contract']).read_text())
        maximum=contract['maximum_seconds']
        if type(maximum) is not int or maximum<=0:
            raise ValueError('positive evaluation process deadline required')
        log = output/f"{job['profile']}_evaluation.log"
        with log.open('x') as stream:
            result = subprocess.run([sys.executable, '-u', '-m', 'weight_space_repair.comparison',
                '--execute-local', '--contract', job['contract'], '--output', job['output']],
                stdout=stream, stderr=subprocess.STDOUT, timeout=maximum+100)
        results.append(dict(**job, returncode=result.returncode))
        atomic_json(output/'execution_results.json', results)
        if result.returncode:
            raise RuntimeError('comparison stopped; preserve partial artifacts, no automatic retry')
    if len(plan['jobs']) == 2:
        # Both models intentionally receive the same newly drawn physical starts.
        starts = [json.loads((Path(j['output'])/'initializations.json').read_text())['records'] for j in plan['jobs']]
        for left, right in zip(*starts):
            if any(left[key] != right[key] for key in ('state_sha256','rgb_sha256','xml_sha256')):
                raise ValueError('cross-profile starts differ')
    atomic_json(output/'completion.json', dict(status='finished', results=results, skipped=plan['skipped']))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--pilot', type=Path)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--execute-local', action='store_true')
    args = parser.parse_args()
    if args.pilot:
        prepare(args.pilot, args.output)
    if args.execute_local:
        execute(args.output)
