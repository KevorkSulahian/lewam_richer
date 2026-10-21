"""Verify actual replay/cache/expert artifacts; never submits a compute job."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import json
import sys
import xml.etree.ElementTree as ET
import numpy as np
ROOT = Path(__file__).resolve().parents[2]; sys.path.insert(0, str(ROOT))
from lewam.rich_supervision.recovery import RUN_ID, REFERENCE_RUN, FAILURE_NAMES, PHASE_NAMES, failure_category, expert_gate, require_training_episode
from lewam.rich_supervision.provenance import atomic_json, file_sha256, utc_now


def main():
    import modal
    volume = modal.Volume.from_name('lewam-rich-supervision-storage')
    ev = ROOT/'experiments/rich_supervision/evidence/modal'/RUN_ID/'recovery'
    bulk = ROOT.parent/'artifacts/recovery'/RUN_ID; bulk.mkdir(parents=True, exist_ok=True)
    remote = f'/results/rich_supervision/modal/{RUN_ID}/recovery'
    def retrieve(relative, expected):
        target = bulk/relative; target.parent.mkdir(parents=True, exist_ok=True)
        if not target.exists(): target.write_bytes(b''.join(volume.read_file(f'{remote}/{relative}')))
        assert file_sha256(target) == expected
        return target
    audit = json.loads((ev/'audit_v3/summary.json').read_text())
    proof = json.loads((ev/'cache_proof/summary.json').read_text())
    assert audit['status'] == proof['status'] == 'passed' and audit['native_cache']
    p = proof['exact_replay_proof']; assert p['full_action_replay_max_state_error'] == 0
    assert p['native_success'] and p['recovered_cached_success'] and not p['ordinary_forward_success']
    assert p['packed_state_exact_after_reconstruction'] and p['contact_pairs_equal']
    assert max(p['cached_geometry_max_errors'].values()) < 1e-12 and p['timestep'] == .002 and p['integrator'] == 0
    assert file_sha256(ROOT/'lewam/rich_supervision/recovery.py') == proof['helper_sha256']
    counts = {name: 0 for name in FAILURE_NAMES}
    for seed, summary in audit['seeds'].items():
        path = retrieve(f'audit_v3/phases_{seed}.npz', summary['phases_sha256'])
        original = ROOT/'experiments/rich_supervision/evidence/modal'/REFERENCE_RUN/f'coverage_duration/evaluations/frozen_{seed}_r0/outcome.json'
        outcome = json.loads(original.read_text()); assert outcome['trace_sha256'] == summary['trace_sha256']
        with np.load(path) as arrays:
            phases = arrays['phases']; masks = arrays['execution_masks']
            assert phases.dtype == masks.dtype == bool and phases.shape == (*masks.shape, 4)
            assert len(summary['records']) == 30
            for i, record in enumerate(summary['records']):
                values = phases[masks[:, i], i]
                assert record['index'] == i and record['episode_id'] == outcome['episode_ids'][i]
                assert record['native_success'] == outcome['episode_successes'][i]
                assert record['initial_rgb_matches'] and record['terminal_success_agrees']
                assert bool(values[-1, 2] and values[-1, 3]) == record['native_success']
                assert record['ever'] == dict(zip(PHASE_NAMES, map(bool, values.any(axis=0))))
                assert record['final'] == dict(zip(PHASE_NAMES, map(bool, values[-1])))
                assert record['category'] == failure_category(values, record['native_success'])
                if not record['native_success']: counts[record['category']] += 1
    assert counts == audit['failure_counts'] and audit['target_category'] == max(FAILURE_NAMES, key=lambda x: counts[x])
    split = json.loads((ROOT/'experiments/rich_supervision/evidence/modal/q-prepare-20261019-v4/q_prepare/split.json').read_text())
    results = {}; videos = {}
    for stage, method, cases in [('expert', 'tracking', 32), ('expert_repair', 'object', 16), ('expert_release', 'object', 16)]:
        summary = json.loads((ev/stage/'summary.json').read_text())
        assert summary['status'] in ('passed', 'expert_gate_failed') and summary['attempts'] == cases
        assert summary['split_sha256'] == split['sha256'] and not summary['training'] and not summary['test_evaluated']
        assert summary['source_sha256'] == file_sha256(ev.parent/f'{stage}_source/source/scripts/rich/validate_recovery_expert.py')
        records = summary['records']; assert len(records) == cases
        assert {r['episode_id'] for r in records} == set(sorted(split['partitions']['train'])[:8])
        def verify(record):
            require_training_episode(split, record['episode_id'])
            assert record['source_partition'] == 'train' and not record['initial_success']
            path = retrieve(f"{stage}/{record['label']}.npz", record['trace_sha256'])
            with np.load(path) as trace:
                actions = trace['actions']; states = trace['states']; flags = trace['native_success']; intervention = trace['intervention']
                assert len(actions) == len(states) == len(flags) == len(intervention) == record['steps']
                assert np.isfinite(actions).all() and np.isfinite(states).all()
                assert actions.shape[1] == 7 and np.abs(actions).max() <= 1.000001
                assert np.isclose(np.abs(actions).max(), record['max_action_absolute'])
                assert np.array_equal(states[0], trace['start_state'])
                np.testing.assert_allclose(np.diff(states[:, 0]), .05, atol=1e-10, rtol=0)
                if record['perturbed']:
                    assert intervention[:4].all() and not intervention[4:].any()
                    assert bool(flags[:4].any()) == record['success_before_correction']
                else: assert not intervention.any()
                stable = len(flags) >= 3 and bool(flags[-3:].all()) and not bool(intervention[-3:].any())
                assert stable == record['persistent_success'] == record['native_success']
            video = retrieve(f"{stage}/{record['label']}.mp4", record['video_sha256'])
            return f"{stage}/{record['label']}", {'sha256': record['video_sha256'], 'local': str(video),
                'volume': f"{remote}/{stage}/{record['label']}.mp4", 'trace_sha256': record['trace_sha256']}
        with ThreadPoolExecutor(4) as pool: videos.update(dict(pool.map(verify, records)))
        selected = [r for r in records if r['method'] == method]
        gate = expert_gate(selected); assert gate == summary['expert_gate']
        assert (summary['status'] == 'passed') == gate['passed']
        for row in records:
            control = next(r for r in records if r['episode_id'] == row['episode_id'] and r['method'] == row['method'] and not r['perturbed'])
            assert row['control_success'] == control['native_success']
        tests = ET.parse(ev/f'{stage}_tests.xml').getroot().find('testsuite').attrib
        assert int(tests['failures']) == int(tests['errors']) == int(tests['skipped']) == 0
        results[stage] = {'status': summary['status'], 'gate': gate, 'canonical_tests': int(tests['tests']),
            'records': records, 'summary_sha256': file_sha256(ev/stage/'summary.json')}
    compute = [json.loads(p.read_text()) for p in ev.glob('compute_*.json')]
    total = sum(r['resource_proxy_usd_not_invoice'] for r in compute)
    comparison = {'status': 'passed', 'checked_at': utc_now(), 'run_id': RUN_ID,
        'failure_counts': counts, 'native_recordings': 60, 'unique_validation_starts': 30,
        'initial_rgb_matches': 60, 'native_terminal_matches': 60, 'target': audit['target_category'],
        'expert_results': results, 'verified_videos': videos, 'verified_expert_attempts': len(videos),
        'requested_function_resource_proxy_usd_not_invoice': total,
        'cache_proof_sha256': file_sha256(ev/'cache_proof/summary.json'),
        'audit_sha256': file_sha256(ev/'audit_v3/summary.json'), 'analyzer_sha256': file_sha256(Path(__file__)),
        'training_started': False, 'test_evaluated': False,
        'population': 'Existing familiar validation recordings diagnose failures; all expert attempts use eight training demonstrations. No new learned-policy result.'}
    atomic_json(ev/'comparison.json', comparison)
    print(json.dumps({'status': 'passed', 'expert_gate': results['expert_release']['gate'], 'videos': len(videos), 'proxy_usd': total}))


if __name__ == '__main__': main()
