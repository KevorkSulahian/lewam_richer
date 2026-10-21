"""Persist and read back the recovery evidence; verify this study's apps stopped."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import hashlib
import json
import subprocess
import sys
import xml.etree.ElementTree as ET
import modal
ROOT = Path(__file__).resolve().parents[2]; sys.path.insert(0, str(ROOT))
from lewam.rich_supervision.recovery import RUN_ID
from lewam.rich_supervision.provenance import atomic_json, file_sha256, utc_now


def main():
    exp = ROOT/'experiments/rich_supervision'; evidence = exp/'evidence/modal'/RUN_ID; ev = evidence/'recovery'
    comp = json.loads((ev/'comparison.json').read_text()); build = json.loads((ev/'report_build.json').read_text())
    assert comp['status'] == build['status'] == 'passed' and not comp['training_started']
    assert file_sha256(ev/'comparison.json') == build['comparison_sha256']
    assert file_sha256(ROOT/'scripts/rich/analyze_recovery.py') == comp['analyzer_sha256']
    assert file_sha256(ROOT/'scripts/rich/report_recovery.py') == build['renderer_sha256']
    assert file_sha256(exp/'RECOVERY_REPORT.md') == build['report_sha256']
    for name, digest in build['figure_sha256'].items(): assert file_sha256(exp/'figures'/name) == digest
    viewer = Path(build['viewer']); qa = json.loads((viewer/'browser_validation.json').read_text())
    assert qa['status'] == 'passed' and qa['binding']['sourceMatches'] and qa['binding']['findingMatches']
    assert len(qa['methods']) == len(qa['episodes']) == 8 and qa['uncaught_exceptions'] == 0
    for name, digest in build['viewer_sha256'].items(): assert file_sha256(viewer/name) == digest
    manifest = json.loads((viewer/'manifest.json').read_text()); assert len(manifest['videos']) == 64
    for name, record in manifest['videos'].items(): assert file_sha256(viewer/name) == record['sha256']
    for folder in evidence.glob('*_source'):
        for name, digest in json.loads((folder/'source_manifest.json').read_text()).items():
            assert file_sha256(folder/'source'/name) == digest
    for stage in ['audit', 'audit_v2', 'terminal', 'terminal2', 'cache_proof', 'audit_v3', 'expert', 'expert_repair', 'expert_release']:
        protected = json.loads((ev/f'protected_{stage}.json').read_text())
        assert protected['status'] == 'passed' and protected['verified_file_count'] == 54
    apps = {json.loads(p.read_text())['app_id'] for p in evidence.glob('call_*.json')}
    apps.add(json.loads((evidence/'launch_argument_error.json').read_text())['app_id'])
    query='''import asyncio,json,sys,subprocess
from modal.client import _Client
from modal_proto import api_pb2
async def main():
 c=await _Client.from_env();rows=[]
 for aid in sys.argv[1:]:
  r=await c.stub.AppGetLifecycle(api_pb2.AppGetLifecycleRequest(app_id=aid))
  if api_pb2.AppState.Name(r.lifecycle.app_state)!='APP_STATE_STOPPED':
   subprocess.run([sys.executable,'-m','modal','app','stop',aid],check=True,capture_output=True)
   r=await c.stub.AppGetLifecycle(api_pb2.AppGetLifecycleRequest(app_id=aid))
  rows.append(dict(app_id=aid,state=api_pb2.AppState.Name(r.lifecycle.app_state),stopped_at=r.lifecycle.stopped_at))
 print(json.dumps(rows))
asyncio.run(main())
'''
    rows = json.loads(subprocess.check_output([sys.executable, '-c', query, *sorted(apps)], text=True))
    containers = json.loads(subprocess.check_output([sys.executable, '-m', 'modal', 'container', 'list', '--json'], text=True))
    own = [r for r in containers if r['app_id'] in apps]
    assert len(rows) == 9 and all(r['state'] == 'APP_STATE_STOPPED' for r in rows) and not own
    atomic_json(ev/'shutdown.json', {'status':'passed','checked_at':utc_now(),'apps':rows,'active_containers':own,
        'scope':'Only exact app IDs in this recovery study; RLM resources untouched'})
    atomic_json(ev/'browser_validation.json', qa)
    suites = ET.parse(exp/'evidence/local/recovery_tests.xml').getroot().findall('testsuite')
    tests = {key:sum(int(s.attrib[key]) for s in suites) for key in ['tests','failures','errors','skipped']}
    assert tests['errors'] == tests['failures'] == 0
    prefix = f'/artifacts/recovery/{RUN_ID}'
    files = [ROOT/'AGENTS.md', ROOT/'.gitignore', ROOT/'modal_recovery.py', ROOT/'lewam/rich_supervision/recovery.py',
        exp/'RECOVERY_RUN.md', exp/'RECOVERY_STATUS.md', exp/'RECOVERY_REPORT.md', exp/'README.md', exp/'IMPLEMENTATION_STATUS.md',
        exp/'evidence/local/recovery_tests.xml']
    files += list((ROOT/'scripts/rich').glob('*recovery*'))
    files += list((ROOT/'tests/rich_supervision').glob('test_recovery*.py'))
    files += [exp/'figures'/name for name in build['figure_sha256']]
    files += [p for p in evidence.rglob('*') if p.is_file() and p.suffix in {'.json','.xml','.txt','.py','.md','.mjs','.html'} and p.name!='artifact_verification.json']
    pairs = [(p, f'{prefix}/report/{p.relative_to(ROOT)}') for p in dict.fromkeys(files) if p.is_file()]
    pairs += [(viewer/name, f'{prefix}/viewer/{name}') for name in ['index.html','data.json','data.js','manifest.json','browser_validation.json','viewer_desktop.png','viewer_mobile.png',*manifest['videos']]]
    volume = modal.Volume.from_name('lewam-rich-supervision-storage')
    print(json.dumps({'phase':'upload_and_readback','files':len(pairs),'apps_stopped':len(rows)}), flush=True)
    with volume.batch_upload(force=True) as batch:
        for local, remote in pairs: batch.put_file(local, remote)
    def readback(pair):
        local, remote = pair; digest = hashlib.sha256(); size = 0
        for chunk in volume.read_file(remote): digest.update(chunk); size += len(chunk)
        assert digest.hexdigest() == file_sha256(local) and size == local.stat().st_size
        return {'volume_path':remote,'sha256':digest.hexdigest(),'bytes':size}
    with ThreadPoolExecutor(4) as pool: verified = list(pool.map(readback, pairs))
    atomic_json(ev/'artifact_verification.json', {'status':'passed','checked_at':utc_now(),'volume':'lewam-rich-supervision-storage',
        'prefix':prefix,'verified_readback_files':len(verified),'files':verified,'apps_stopped':len(rows),
        'active_project_containers':0,'local_tests':tests,'canonical_latest_expert_tests':comp['expert_results']['expert_release']['canonical_tests'],
        'expert_videos_and_traces_verified':64,'browser_validation':'passed','training_started':False,'test_evaluated':False})
    with volume.batch_upload(force=True) as batch: batch.put_file(ev/'artifact_verification.json', f'{prefix}/artifact_verification.json')
    assert b''.join(volume.read_file(f'{prefix}/artifact_verification.json')) == (ev/'artifact_verification.json').read_bytes()
    print(json.dumps({'status':'passed','readback_files':len(verified),'apps_stopped':len(rows)}))


if __name__ == '__main__': main()
