"""Independently verify the matched traces and summarize ordered paired outcomes."""
from pathlib import Path
import argparse
import json
import sys
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from lewam.rich_supervision.provenance import atomic_json, file_sha256, utc_now
from lewam.rich_supervision.replay import validate_execution_masks, compare_numeric, compare_trajectory
from lewam.rich_supervision.matched import CHECKPOINTS, paired_counts
from lewam.rich_supervision.baseline import episode_successes


def main():
    import modal
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run-id', default='matched-evaluation-20261020-v1')
    args = p.parse_args()
    volume = modal.Volume.from_name('lewam-rich-supervision-storage')
    exp = ROOT / 'experiments/rich_supervision'
    ev = exp / 'evidence/modal' / args.run_id / 'matched_evaluation'
    bulk = ROOT.parent / 'artifacts/matched_evaluation' / args.run_id
    bulk.mkdir(parents=True, exist_ok=True)
    manifest_path = ROOT.parent / 'artifacts/full_replay/full-replay-20261020-v1/pilot_validation.json'
    manifest = json.loads(manifest_path.read_text())
    budgets = [2 * r['goal_offset'] for r in manifest['episodes']]
    results, traces, stages, phase_arrays, configs = {}, {}, {}, {}, {}
    provenance = {}
    for arm in CHECKPOINTS:
        config_path = bulk / f'config_{arm}.json'
        config_path.write_bytes(b''.join(volume.read_file(
            f'/checkpoints/stage_{arm}_staged-dense-seed7-20261020-v1/lewam_config.json')))
        configs[arm] = json.loads(config_path.read_text())
        if arm == 'frozen':
            folder = exp / 'evidence/modal/full-replay-20261020-v1/full_replay/repeat_0'
            remote = '/results/rich_supervision/modal/full-replay-20261020-v1/full_replay/repeat_0'
            local = ROOT.parent / 'artifacts/full_replay/full-replay-20261020-v1/repeat_0'
        else:
            directory = 'ordinary_thread4' if arm == 'ordinary' else arm
            folder = ev / directory
            remote = f'/results/rich_supervision/modal/{args.run_id}/matched_evaluation/{directory}'
            local = bulk / directory
        local.mkdir(parents=True, exist_ok=True)
        outcome = json.loads((folder / 'outcome.json').read_text())
        assert outcome['status'] == 'passed' and outcome['full_trajectory']
        assert outcome['checkpoint_sha256'] == CHECKPOINTS[arm]
        assert outcome['manifest_sha256'] == file_sha256(manifest_path)
        assert outcome['flow_seed'] == 70007 and outcome['variant'] == 'native' and not outcome['test_evaluated']
        assert outcome['process_seed'] is None
        flags = episode_successes((folder / 'native_results.txt').read_text(), expected_count=20)
        assert flags == outcome['full_result']['episode_successes']
        # The native World metric is a percentage, with ordinary floating roundoff.
        assert np.isclose(sum(flags) * 5, outcome['full_result']['success_rate'])
        for name, expected in [('traces.npz', outcome['trace_sha256']), ('replans.json', outcome['replans_sha256'])]:
            target = local / name
            if not target.exists(): target.write_bytes(b''.join(volume.read_file(remote + '/' + name)))
            assert file_sha256(target) == expected
        with np.load(local / 'traces.npz') as archive:
            trace = {name: archive[name].copy() for name in archive.files}
        masks = trace['execution_masks']
        validate_execution_masks(masks, trace['terminated'], trace['truncated'], budgets)
        assert np.array_equal(trace['terminated'].any(axis=0), flags)
        assert np.array_equal(trace['states'][1:], trace['post_states'][:-1])
        assert np.array_equal(trace['final_states'], trace['post_states'][-1])
        assert len(trace['actions']) == outcome['world_steps']
        assert np.isfinite(trace['actions'][masks]).all()
        stage_name = ('recovered_stages_v2_frozen' if arm == 'frozen' else
                      'stages_ordinary_thread4' if arm == 'ordinary' else 'stages_staged')
        stage = json.loads((ev / stage_name / 'summary.json').read_text())
        assert stage['status'] == 'passed' and stage['trace_sha256'] == outcome['trace_sha256']
        assert [r['native_success'] for r in stage['records']] == flags
        phase_file = bulk / f'phases_{arm}.npz'
        if not phase_file.exists():
            phase_file.write_bytes(b''.join(volume.read_file(f'/results/rich_supervision/modal/{args.run_id}/matched_evaluation/{stage_name}/phases.npz')))
        assert file_sha256(phase_file) == stage['phase_sha256']
        with np.load(phase_file) as archive:
            assert np.array_equal(archive['execution_masks'], masks)
            phase_arrays[arm] = archive['phases'].copy()
        phase = phase_arrays[arm]
        assert phase.dtype == bool and phase.shape == (*masks.shape, 4)
        for i, row in enumerate(stage['records']):
            values = phase[masks[:, i], i]
            assert i == row['index'] and row['executed'] == len(values)
            assert row['ever'] == dict(zip(stage['phase_names'], map(bool, values.any(axis=0))))
            assert row['final'] == dict(zip(stage['phase_names'], map(bool, values[-1])))
        traces[arm] = trace; stages[arm] = stage; results[arm] = outcome
        provenance[arm] = {'outcome_sha256': file_sha256(folder / 'outcome.json'),
            'stages_sha256': file_sha256(ev / stage_name / 'summary.json'),
            'trace_sha256': outcome['trace_sha256'], 'replans_sha256': outcome['replans_sha256'],
            'checkpoint_sha256': CHECKPOINTS[arm], 'remote_trace_directory': remote,
            'local_trace_directory': str(local), 'phase_sha256': stage['phase_sha256']}
        provenance[arm]['model_config_sha256'] = file_sha256(config_path)
    checks = {}
    assert len({stages[a]['task_definition_sha256'] for a in CHECKPOINTS}) == 1
    for arm in ['ordinary', 'staged']:
        assert configs[arm] == configs['frozen'], 'Model/action-normalization configuration differs'
        a, b = traces['frozen'], traces[arm]
        initial = {name: compare_numeric(a[name], b[name]) for name in a if name.startswith('initial_')}
        initial_mismatches = [key for key, value in initial.items() if not value['equal']]
        # Distinct private RNG states are recorded; no assumption that those states match.
        assert not initial_mismatches, initial_mismatches
        source = {key: results['frozen']['source_sha256'][key] == results[arm]['source_sha256'][key]
                  for key in results['frozen']['source_sha256'] if key != 'sidecar'}
        assert all(source.values())
        assert results['frozen']['runtime'] == results[arm]['runtime']
        settings = ['torch_threads', 'torch_interop_threads', 'cudnn_version', 'matmul_precision',
                    'cuda_matmul_tf32', 'cudnn_tf32', 'thread_environment']
        assert all(results['frozen']['hardware'][key] == results[arm]['hardware'][key] for key in settings)
        assert results['frozen']['native_budget'] == results[arm]['native_budget'] == max(budgets)
        checks[arm] = {'initial_numeric_fields_equal': len(initial), 'protected_runtime_sources_equal': source,
            'runtime_and_backend_equal': True, 'native_global_budget': max(budgets), 'model_config_equal': True}
    categories = ['success', 'never_assembled', 'assembly_lost', 'hanging_incomplete']
    counts = {arm: {category: sum(r['failure_category'] == category for r in stages[arm]['records'])
                   for category in categories} for arm in CHECKPOINTS}
    paired = {arm: paired_counts(results['frozen']['full_result']['episode_successes'],
                                results[arm]['full_result']['episode_successes']) for arm in ['ordinary', 'staged']}
    historical = {}
    old = exp / 'evidence/modal/staged-dense-seed7-20261020-v1/staged_comparison'
    for arm in CHECKPOINTS:
        previous = json.loads((old / arm / 'evaluation_outcome.json').read_text())
        previous_videos = json.loads((old / arm / 'video_manifest.json').read_text())
        historical[arm] = {'successes': previous['successes'], 'episode_successes': previous['episode_successes'],
            'changed_indices': [i for i in range(20) if previous['episode_successes'][i] != results[arm]['full_result']['episode_successes'][i]],
            'byte_identical_native_videos': sum(previous_videos[name]['sha256'] == record['sha256']
                for name, record in results[arm]['video_manifest'].items())}
    original_outcome = json.loads((ev / 'ordinary/outcome.json').read_text())
    original_path = bulk / 'ordinary/traces.npz'
    if not original_path.exists():
        original_path.parent.mkdir(exist_ok=True)
        original_path.write_bytes(b''.join(volume.read_file(
            f'/results/rich_supervision/modal/{args.run_id}/matched_evaluation/ordinary/traces.npz')))
    assert file_sha256(original_path) == original_outcome['trace_sha256']
    with np.load(original_path) as archive:
        original_trace = {key: archive[key].copy() for key in ['actions','post_states','execution_masks']}
    thread_comparison = {}
    for key in ['actions', 'post_states']:
        values = compare_trajectory(original_trace[key], traces['ordinary'][key],
            original_trace['execution_masks'], traces['ordinary']['execution_masks'])
        values['executed'].pop('per_step_max_absolute_finite_difference')
        thread_comparison[key] = values
    summary = {'status': 'passed', 'created_at': utc_now(), 'run_id': args.run_id,
        'arms': list(CHECKPOINTS), 'successes': {arm: sum(results[arm]['full_result']['episode_successes']) for arm in CHECKPOINTS},
        'episode_successes': {arm: results[arm]['full_result']['episode_successes'] for arm in CHECKPOINTS},
        'paired_vs_frozen': paired, 'failure_categories': counts, 'stages': stages,
        'initial_and_runtime_checks': checks, 'provenance': provenance,
        'hardware': {arm: results[arm]['hardware'] for arm in CHECKPOINTS},
        'episodes': manifest['episodes'], 'manifest_sha256': file_sha256(manifest_path),
        'executed': {arm: traces[arm]['execution_masks'].sum(axis=0).tolist() for arm in CHECKPOINTS},
        'world_steps': {arm: len(traces[arm]['actions']) for arm in CHECKPOINTS},
        'historical_staged_study': historical, 'new_rollouts': 60, 'primary_new_rollouts': 40, 'unique_starts': 20,
        'original_ordinary_thread8': original_outcome, 'ordinary_thread_control_numeric': thread_comparison,
        'reference': 'Predeclared completed full replay repeat 0; repeat 1 corroborated identical traces, not pooled.',
        'pretraining_evaluation_overlap': True, 'training': False, 'test_evaluated': False,
        'limits': 'One training seed, twenty familiar starts, a reused verified reference, unresolved historical variation. Reconstruction is diagnostic; native task flags control success. No causal/generalization or significance claim.'}
    atomic_json(ev / 'comparison.json', summary)
    print(json.dumps({key: summary[key] for key in ['status', 'successes', 'paired_vs_frozen', 'failure_categories']}, indent=2))


if __name__ == '__main__': main()
