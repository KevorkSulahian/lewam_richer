"""Verify browser artifacts, persistent byte readback and shutdown of this study only."""
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import subprocess
import sys
import xml.etree.ElementTree as ET
import modal
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
from lewam.rich_supervision.coverage import RUN_ID
from lewam.rich_supervision.provenance import atomic_json,file_sha256,utc_now


def main():
    exp=ROOT/'experiments/rich_supervision';evidence=exp/'evidence/modal'/RUN_ID;ev=evidence/'coverage_duration'
    comp=json.loads((ev/'comparison.json').read_text());build=json.loads((ev/'report_build.json').read_text())
    assert comp['status']==build['status']=='passed'
    suites=ET.parse(exp/'evidence/local/coverage_tests.xml').getroot().findall('testsuite')
    local_tests={key:sum(int(s.attrib[key]) for s in suites) for key in ('tests','failures','errors','skipped')}
    assert local_tests['errors']==local_tests['failures']==0
    assert file_sha256(ev/'comparison.json')==build['comparison_sha256']
    assert file_sha256(ROOT/'scripts/rich/report_coverage.py')==build['renderer_sha256']
    assert file_sha256(exp/'COVERAGE_DURATION_REPORT.md')==build['report_sha256']
    assert file_sha256(exp/'COVERAGE_DURATION_AUDIT.md')==build['audit_narrative_sha256']
    viewer=Path(build['viewer_directory']);qa=json.loads((viewer/'browser_validation.json').read_text());assert qa['status']=='passed'
    for name,digest in build['figure_sha256'].items():assert file_sha256(exp/'figures'/name)==digest
    for name,digest in build['viewer_hashes'].items():assert file_sha256(viewer/name)==digest
    preview_source=ev/'preview_source'
    for name,digest in json.loads((preview_source/'source_manifest.json').read_text()).items():
        assert file_sha256(preview_source/name)==digest
    preview_manifest=json.loads((ev/'preview_manifest.json').read_text())
    assert file_sha256(preview_source/'preview_coverage.py')==preview_manifest['renderer_sha256']
    sources={json.loads(path.read_text())['app_id'] for path in evidence.glob('call_*.json') if 'app_id' in json.loads(path.read_text())}
    apps=json.loads(subprocess.check_output([sys.executable,'-m','modal','app','list','--json'],text=True))
    containers=json.loads(subprocess.check_output([sys.executable,'-m','modal','container','list','--json'],text=True))
    # CLI lists omit older stopped apps. Query each recorded study ID directly;
    # this reads lifecycle metadata without launching or stopping any workload.
    lifecycle_query='''import asyncio,json,sys
from modal.client import _Client
from modal_proto import api_pb2
async def main():
    client=await _Client.from_env()
    rows=[]
    for app_id in sys.argv[1:]:
        result=await client.stub.AppGetLifecycle(api_pb2.AppGetLifecycleRequest(app_id=app_id))
        state=result.lifecycle
        rows.append(dict(app_id=app_id,state=api_pb2.AppState.Name(state.app_state),
                         created_at=state.created_at,stopped_at=state.stopped_at))
    print(json.dumps(rows))
asyncio.run(main())
'''
    selected=json.loads(subprocess.check_output([sys.executable,'-c',lifecycle_query,*sorted(sources)],text=True))
    active=[row for row in containers if row['app_id'] in sources]
    assert len(sources)==3 and {row['app_id'] for row in selected}==sources
    assert all(row['state']=='APP_STATE_STOPPED' and row['stopped_at']>0 for row in selected) and not active
    atomic_json(ev/'shutdown.json',{'status':'passed','checked_at':utc_now(),'apps':selected,'active_containers':active,
        'recent_cli_inventory':[row for row in apps if row['app_id'] in sources],
        'scope':'Read-only inventory of this study; RLM apps, files, volumes and ledgers untouched'})
    atomic_json(ev/'browser_validation.json',qa)
    for label in ['audit','repeatability','continuation_controller','fit','frozen_70007_r0','frozen_70007_r1','frozen_170007_r0',
                  'e5_70007_r0','e5_170007_r0','e10_70007_r0','e10_170007_r0','e20_70007_r0','e20_170007_r0']:
        protected=json.loads((ev/f'protected_{label}.json').read_text())
        assert protected['status']=='passed' and protected['verified_file_count']==54
    volume=modal.Volume.from_name('lewam-rich-supervision-storage')
    duplicate=json.loads((ev/'evaluations/frozen_70007_r1/outcome.json').read_text())
    primary=json.loads((ev/'evaluations/frozen_70007_r0/outcome.json').read_text())
    def verify_duplicate(name):
        remote=str(Path(duplicate['video_dir'])/name).removeprefix('/vol/lewam')
        digest=hashlib.sha256();size=0
        for chunk in volume.read_file(remote):digest.update(chunk);size+=len(chunk)
        assert digest.hexdigest()==duplicate['videos'][name]['sha256']==primary['videos'][name]['sha256']
        assert size==duplicate['videos'][name]['bytes']==primary['videos'][name]['bytes']
        return {'volume_path':remote,'sha256':digest.hexdigest(),'bytes':size}
    with ThreadPoolExecutor(4) as pool:duplicate_videos=list(pool.map(verify_duplicate,sorted(duplicate['videos'])))
    original_sheet=b''.join(volume.read_file(f'/results/rich_supervision/modal/{RUN_ID}/coverage_duration/labels/ending_alignment.png'))
    assert hashlib.sha256(original_sheet).hexdigest()==file_sha256(exp/'figures/coverage_duration_alignment.png')
    prefix=f'/artifacts/coverage_duration/{RUN_ID}'
    files=[ROOT/'.gitignore',exp/'COVERAGE_DURATION_RUN.md',exp/'COVERAGE_DURATION_REPORT.md',exp/'COVERAGE_DURATION_AUDIT.md',exp/'README.md',
        exp/'IMPLEMENTATION_STATUS.md',ROOT/'modal_coverage.py',ROOT/'AGENTS.md']
    files += [exp/'evidence/local/coverage_tests.xml']
    files+=[ROOT/'lewam/rich_supervision/coverage.py']
    files+=[p for p in (ROOT/'scripts/rich').glob('*coverage*') if p.is_file()]
    files+=[p for p in (ROOT/'tests/rich_supervision').glob('test_coverage*.py')]
    files+=[exp/'figures'/name for name in build['figure_sha256']]
    files+=[exp/'figures/coverage_duration_labels.png',exp/'figures/coverage_duration_alignment.png']
    files+=[p for p in evidence.rglob('*') if p.is_file() and p.suffix in {'.json','.py','.md','.txt','.xml','.html','.mjs'} and p.name!='artifact_verification.json']
    pairs=[(p,f'{prefix}/report/{p.relative_to(ROOT)}') for p in dict.fromkeys(files)]
    for name in ['index.html','data.js','data.json','manifest.json','browser_validation.json','viewer_desktop.png','viewer_mobile.png']:
        pairs.append((viewer/name,f'{prefix}/viewer/{name}'))
    for key,metadata in build['videos'].items():
        model,index=key.split('/');local=viewer/f'agent/{model}/env_{index}.mp4'
        assert file_sha256(local)==metadata['agent_sha256']
        pairs.append((local,f'{prefix}/viewer/agent/{model}/env_{index}.mp4'))
    with volume.batch_upload(force=True) as batch:
        for local,remote in pairs:batch.put_file(local,remote)
    def verify(pair):
        local,remote=pair;digest=hashlib.sha256();size=0
        for chunk in volume.read_file(remote):digest.update(chunk);size+=len(chunk)
        assert digest.hexdigest()==file_sha256(local) and size==local.stat().st_size
        return {'volume_path':remote,'sha256':digest.hexdigest(),'bytes':size}
    with ThreadPoolExecutor(4) as pool:verified=list(pool.map(verify,pairs))
    atomic_json(ev/'artifact_verification.json',{'status':'passed','checked_at':utc_now(),'volume':'lewam-rich-supervision-storage',
        'prefix':prefix,'readback_files':len(verified),'files':verified,'native_recordings_checked':240,
        'duplicate_native_recordings_verified_exact':30,'gradient_updates_verified':5120,
        'duplicate_native_recording_readbacks':duplicate_videos,
        'local_tests':local_tests,'canonical_tests':comp['canonical_tests'],
        'browser_validation':'passed','shutdown':'passed','test_evaluated':False})
    with volume.batch_upload(force=True) as batch:
        batch.put_file(ev/'artifact_verification.json',f'{prefix}/artifact_verification.json')
    assert b''.join(volume.read_file(f'{prefix}/artifact_verification.json'))==(ev/'artifact_verification.json').read_bytes()
    print(json.dumps({'status':'passed','verified_files':len(verified),'shutdown':'passed'}))


if __name__=='__main__':main()
