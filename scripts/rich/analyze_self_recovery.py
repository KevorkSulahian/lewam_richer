"""Read back and independently verify every recorded frozen-policy attempt."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import json
import sys
import xml.etree.ElementTree as ET
import numpy as np
ROOT = Path(__file__).resolve().parents[2]; sys.path.insert(0, str(ROOT))
from lewam.rich_supervision.self_recovery import RUN_ID, attempt_plan, paired_gate, validate_trace
from lewam.rich_supervision.recovery import require_training_episode
from lewam.rich_supervision.replay import array_sha256
from lewam.rich_supervision.provenance import atomic_json, file_sha256, utc_now
from scripts.rich.report_improvements import frame_count


def main():
    import modal
    volume = modal.Volume.from_name('lewam-rich-supervision-storage')
    ev = ROOT/'experiments/rich_supervision/evidence/modal'/RUN_ID/'self_recovery_v2'
    bulk = ROOT.parent/'artifacts/self_recovery'/RUN_ID; bulk.mkdir(parents=True, exist_ok=True)
    remote = f'/results/rich_supervision/modal/{RUN_ID}/self_recovery_v2'
    summary = json.loads((ev/'feasibility/summary.json').read_text())
    assert summary['status'] in ('passed', 'generator_gate_failed') and summary['attempts'] == 32
    split = json.loads((ROOT/'experiments/rich_supervision/evidence/modal/q-prepare-20261019-v4/q_prepare/split.json').read_text())
    assert summary['split_sha256'] == split['sha256']
    assert not summary['training'] and not summary['test_evaluated'] and summary['pretraining_overlap']
    assert summary['checkpoint_sha256'] == 'f6656e2cddeaf3879bad42fffff585238f1896347b8a46ba0d4f76627ac4c7e0'
    snapshot = ev.parent/'feasibility_v2_source'
    assert file_sha256(snapshot/'source/scripts/rich/collect_self_recovery.py') == summary['source_sha256']
    for name, sha in json.loads((snapshot/'source_manifest.json').read_text()).items():
        assert file_sha256(snapshot/'source'/name) == sha
    protected = json.loads((ev/'protected.json').read_text())
    assert protected['status'] == 'passed' and protected['verified_file_count'] == 54
    suites = ET.parse(ev/'tests.xml').getroot().findall('testsuite')
    tests = {key: sum(int(s.attrib[key]) for s in suites) for key in ['tests','failures','errors','skipped']}
    assert tests['tests'] == 5 and tests['failures'] == tests['errors'] == tests['skipped'] == 0
    records = summary['records']; plan = json.loads((ev/'feasibility/plan.json').read_text())
    assert len(records) == len(plan) == 32
    for row, case in zip(records, plan):
        assert all(row[k] == v for k, v in case.items())
        require_training_episode(split, row['episode_id'])
    assert {r['episode_id'] for r in records} == set(sorted(split['partitions']['train'])[:8])
    def retrieve(relative, expected):
        target = bulk/relative; target.parent.mkdir(parents=True, exist_ok=True)
        if not target.exists(): target.write_bytes(b''.join(volume.read_file(f'{remote}/{relative}')))
        assert file_sha256(target) == expected
        return target
    def verify(row):
        label = row['label']; path = retrieve(f'feasibility/{label}.npz', row['trace_sha256'])
        video = retrieve(f'feasibility/{label}.mp4', row['video_sha256'])
        noise = retrieve(f'feasibility/{label}_noise.json', row['noise_sha256'])
        with np.load(path) as trace:
            assert validate_trace(trace, row['perturbed']) == row['native_success']
            assert np.array_equal(trace['states'][0], trace['start_state'])
            assert array_sha256(trace['start_state']) == row['start_state_sha256']
            assert array_sha256(trace['rgb'][0]) == row['initial_rgb_sha256']
            assert len(trace['actions']) == row['steps']
            np.testing.assert_array_equal(trace['actions'], np.clip(trace['raw_actions'], -1, 1))
            assert np.count_nonzero(trace['raw_actions'] != trace['actions']) == row['clipped_components']
            assert bool(trace['native_success'][:4].any()) == row['success_before_correction'] if row['perturbed'] else not row['success_before_correction']
            assert bool(trace['native_success'].any()) == row['ever_native_success']
            assert np.isclose(np.abs(trace['actions']).max(), row['max_action_absolute'])
            count = (row['steps']-(4 if row['perturbed'] else 0)+4)//5
            draws = json.loads(noise.read_text()); assert len(draws) == count
            assert draws[0]['history_pad'] == [[True, False]]
            assert all(d['history_pad'] == [[False, False]] for d in draws[1:])
        assert frame_count(video) > 1
        return label, dict(trace=str(path), video=str(video), noise=str(noise),
            trace_sha256=row['trace_sha256'], video_sha256=row['video_sha256'])
    with ThreadPoolExecutor(4) as pool: files = dict(pool.map(verify, records))
    for row in records:
        if not row['perturbed']: continue
        control = next(r for r in records if r['episode_id'] == row['episode_id'] and r['flow_seed'] == row['flow_seed'] and not r['perturbed'])
        assert row['initial_rgb_sha256'] == control['initial_rgb_sha256']
        a = json.loads(Path(files[row['label']]['noise']).read_text())
        b = json.loads(Path(files[control['label']]['noise']).read_text())
        assert [r['seed'] for r in a[:min(len(a),len(b))]] == [r['seed'] for r in b[:min(len(a),len(b))]]
        assert [r['noise_sha256'] for r in a[:min(len(a),len(b))]] == [r['noise_sha256'] for r in b[:min(len(a),len(b))]]
    gate = paired_gate(records); assert gate == summary['recovery_gate']
    assert (summary['status'] == 'passed') == gate['passed']
    compute = json.loads((ev/'compute.json').read_text())
    atomic_json(ev/'comparison.json', dict(status='passed', checked_at=utc_now(), records=records,
        recovery_gate=gate, verified_attempts=32, canonical_tests=tests, files=files,
        resource_proxy_usd_not_invoice=compute['resource_proxy_usd_not_invoice'],
        training_started=False, test_evaluated=False, analyzer_sha256=file_sha256(Path(__file__)),
        summary_sha256=file_sha256(ev/'feasibility/summary.json')))
    print(json.dumps({'status':'passed','attempts':32,'gate':gate}))


if __name__ == '__main__': main()
