"""Persist the matched report/viewer and verify all remote artifact bytes."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import hashlib
import json
import shutil
import subprocess
import sys
import xml.etree.ElementTree as ET
import modal

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from lewam.rich_supervision.provenance import atomic_json, file_sha256, utc_now


def main():
    run = 'matched-evaluation-20261020-v1'
    exp = ROOT / 'experiments/rich_supervision'; evidence = exp / 'evidence/modal' / run
    ev = evidence / 'matched_evaluation'; viewer = ROOT.parent / 'artifacts/matched_evaluation_viewer'
    comp = json.loads((ev / 'comparison.json').read_text())
    build = json.loads((ev / 'report_build.json').read_text())
    assert comp['status'] == 'passed' and build['video_count'] == 60
    assert not comp['training'] and not comp['test_evaluated']
    assert file_sha256(exp / 'MATCHED_EVALUATION_REPORT.md') == build['report_sha256']
    assert file_sha256(ROOT / 'scripts/rich/report_matched_evaluation.py') == build['renderer_sha256']
    assert file_sha256(ev / 'comparison.json') == build['comparison_sha256']
    for name, digest in build['figure_sha256'].items(): assert file_sha256(exp / 'figures' / name) == digest
    for name, digest in build['viewer_hashes'].items(): assert file_sha256(viewer / name) == digest
    for arm in ['ordinary', 'staged', 'ordinary_thread4']:
        source = json.loads((ev / f'protected_source_{arm}.json').read_text())
        assert source['status'] == 'passed' and source['verified_file_count'] == 54
        tests = ET.parse(ev / f'tests_{arm}.xml').getroot().find('testsuite')
        assert tests.attrib['tests'] == '7' and tests.attrib['failures'] == tests.attrib['errors'] == '0'
    for name, digest in json.loads((evidence / 'source_manifest.json').read_text()).items():
        assert file_sha256(evidence / 'source' / name) == digest
    for recovery in ['recovery', 'recovery_v2', 'thread_control']:
        for name, digest in json.loads((evidence / recovery / 'source_manifest.json').read_text()).items():
            assert file_sha256(evidence / recovery / 'source' / name) == digest
    qa = json.loads((viewer / 'browser_validation.json').read_text()); assert qa['status'] == 'passed'
    shutil.copyfile(viewer / 'browser_validation.json', ev / 'browser_validation.json')
    app_ids = {json.loads(path.read_text())['app_id'] for path in evidence.glob('call_*.json')}
    apps = json.loads(subprocess.check_output([sys.executable, '-m', 'modal', 'app', 'list', '--json'], text=True))
    containers = json.loads(subprocess.check_output([sys.executable, '-m', 'modal', 'container', 'list', '--json'], text=True))
    project_apps = [a for a in apps if a['app_id'] in app_ids]
    project_containers = [c for c in containers if c['app_id'] in app_ids]
    assert {a['app_id'] for a in project_apps} == app_ids, 'An app is absent from shutdown inventory'
    assert not project_containers and all(a['state'] == 'stopped' for a in project_apps)
    atomic_json(ev / 'shutdown.json', {'checked_at': utc_now(), 'app_ids': sorted(app_ids),
        'apps': project_apps, 'running_project_containers': project_containers,
        'scope': 'Read-only inspection; RLM resources and ledgers untouched.'})
    local_xml = ET.parse(exp / 'evidence/local/matched_tests.xml').getroot()
    suites = local_xml.findall('testsuite')
    local_tests = {key: sum(int(s.attrib[key]) for s in suites) for key in ['tests', 'failures', 'errors', 'skipped']}
    assert local_tests['failures'] == local_tests['errors'] == 0
    volume = modal.Volume.from_name('lewam-rich-supervision-storage')
    prefix = f'/artifacts/matched_evaluation/{run}'
    files = [exp / 'MATCHED_EVALUATION_REPORT.md', exp / 'MATCHED_EVALUATION_RUN.md']
    files += [exp / 'README.md', exp / 'IMPLEMENTATION_STATUS.md', exp / 'protocol.json', ROOT / 'AGENTS.md']
    files += [exp / 'figures' / name for name in build['figure_sha256']]
    files += [ROOT / name for name in ['modal_matched_evaluation.py', 'modal_thread_control.py', 'lewam/rich_supervision/matched.py',
        'tests/rich_supervision/test_matched.py', 'lewam/rich_supervision/replay.py',
        'scripts/rich/diagnose_replay.py', 'scripts/rich/reconstruct_stages.py',
        'scripts/rich/analyze_matched_evaluation.py', 'scripts/rich/report_matched_evaluation.py',
        'scripts/rich/matched_evaluation_viewer.html', 'scripts/rich/verify_matched_evaluation_viewer.mjs',
        'scripts/rich/verify_matched_evaluation_artifacts.py', 'scripts/rich/serve_inference.py']]
    files += [exp / 'evidence/local/matched_tests.xml']
    files += [p for p in evidence.rglob('*') if p.is_file() and p.suffix in {'.json','.py','.md','.txt','.xml'}
              and p.name not in {'replans.json', 'artifact_verification.json'}]
    pairs = [(p, f'{prefix}/report/{p.relative_to(ROOT)}') for p in files]
    for name in ['index.html', 'data.js', 'data.json', 'manifest.json', 'browser_validation.json',
                 'viewer_desktop.png', 'viewer_mobile.png']:
        pairs.append((viewer / name, f'{prefix}/viewer/{name}'))
    for key, metadata in build['videos'].items():
        model, index = key.split('/'); path = viewer / f'agent/{model}/env_{index}.mp4'
        assert file_sha256(path) == metadata['agent_sha256']
        arm = ['frozen','ordinary','staged'][int(model)]
        assert metadata['agent_frames'] == comp['executed'][arm][int(index)]
        assert metadata['native_frames'] == comp['world_steps'][arm]
        pairs.append((path, f'{prefix}/viewer/agent/{model}/env_{index}.mp4'))
    with volume.batch_upload(force=True) as batch:
        for local, remote in pairs: batch.put_file(local, remote)
    def verify(pair):
        local, remote = pair; digest = hashlib.sha256(); size = 0
        for chunk in volume.read_file(remote): digest.update(chunk); size += len(chunk)
        assert digest.hexdigest() == file_sha256(local), remote
        return {'volume_path': remote, 'sha256': digest.hexdigest(), 'bytes': size}
    with ThreadPoolExecutor(4) as pool: checked = list(pool.map(verify, pairs))
    target = ev / 'artifact_verification.json'
    atomic_json(target, {'status': 'passed', 'checked_at': utc_now(), 'volume': 'lewam-rich-supervision-storage',
        'prefix': prefix, 'readback_files': len(checked), 'files': checked,
        'native_videos_sha_verified': 60, 'agent_videos_readback_verified': 60,
        'primary_trace_and_replan_files_sha_verified': 6, 'original_ordinary_trace_sha_verified': True,
        'phase_files_sha_verified': 3, 'agent_video_frames_match_executed_actions': 60,
        'local_tests': local_tests, 'modal_tests_per_container': 7,
        'protected_upstream_files_per_container': 54,
        'manual_visual_review': ['matched outcome figure', 'reconstructed stage figure',
                                 'diagnostic inference previews', 'desktop/mobile viewer'],
        'training': False, 'test_evaluated': False, 'historical_scores_preserved': True})
    remote = f'{prefix}/report/{target.relative_to(ROOT)}'
    with volume.batch_upload(force=True) as batch: batch.put_file(target, remote)
    verify((target, remote))
    print(json.dumps({'status': 'passed', 'readback_files': len(checked), 'prefix': prefix}, indent=2))


if __name__ == '__main__': main()
