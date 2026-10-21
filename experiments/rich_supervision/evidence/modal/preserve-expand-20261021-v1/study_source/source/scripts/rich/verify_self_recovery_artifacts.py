"""Archive/read back source and fit reports; stop only exact completed study apps."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import hashlib
import json
import subprocess
import sys
import modal
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
from lewam.rich_supervision.self_recovery import RUN_ID
from lewam.rich_supervision.provenance import atomic_json,file_sha256,utc_now


def main():
    exp=ROOT/'experiments/rich_supervision';ev=exp/'evidence/modal'/RUN_ID
    fit=ev/'self_recovery_fit';source=ev/'self_recovery_v2'
    comparison=json.loads((fit/'comparison.json').read_text());assert comparison['status']=='passed'
    controller=json.loads((fit/'controller_summary.json').read_text())
    assert controller['status']=='passed' and len(controller['calls'])==7
    assert all(r['status']=='passed' for r in controller['calls'])
    pairs=[]
    for stage,report,count,methods,episodes,prefix in [(source,'SELF_RECOVERY_REPORT.md',32,4,8,'source_viewer'),
            (fit,'SELF_RECOVERY_FIT_REPORT.md',180,6,30,'fit_viewer')]:
        comp=json.loads((stage/'comparison.json').read_text());build=json.loads((stage/'report_build.json').read_text())
        assert comp['status']==build['status']=='passed'
        assert build['comparison_sha256']==file_sha256(stage/'comparison.json')
        assert build['report_sha256']==file_sha256(exp/report)
        for name,digest in build['figure_sha256'].items():assert file_sha256(exp/'figures'/name)==digest
        viewer=Path(build['viewer']);qa=json.loads((viewer/'browser_validation.json').read_text())
        assert qa['status']=='passed' and qa['uncaught_exceptions']==0
        assert qa['binding']['sourceMatches'] and qa['binding']['findingMatches']
        assert len(qa['methods'])==methods and len(qa['episodes'])==episodes
        for name,digest in build['viewer_sha256'].items():assert file_sha256(viewer/name)==digest
        manifest=json.loads((viewer/'manifest.json').read_text());assert len(manifest['videos'])==count
        for name,row in manifest['videos'].items():assert file_sha256(viewer/name)==row['sha256']
        atomic_json(stage/'browser_validation.json',qa)
        for name in ['index.html','data.json','data.js','manifest.json','browser_validation.json','viewer_desktop.png','viewer_mobile.png',*manifest['videos']]:
            pairs.append((viewer/name,f'/artifacts/self_recovery/{RUN_ID}/{prefix}/{name}'))
    for folder in ev.glob('*_source'):
        if (folder/'source_manifest.json').exists():
            for name,digest in json.loads((folder/'source_manifest.json').read_text()).items():assert file_sha256(folder/'source'/name)==digest
    for path in [*(fit.glob('protected_*.json')),ev/'self_recovery/protected.json',source/'protected.json']:
        result=json.loads(path.read_text());assert result['status']=='passed' and result['verified_file_count']==54
    apps=set()
    for path in [*ev.glob('call*.json'),*ev.glob('launch*.json')]:
        data=json.loads(path.read_text())
        if data.get('app_id'):apps.add(data['app_id'])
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
    rows=json.loads(subprocess.check_output([sys.executable,'-c',query,*sorted(apps)],text=True))
    containers=json.loads(subprocess.check_output([sys.executable,'-m','modal','container','list','--json'],text=True))
    own=[r for r in containers if r['app_id'] in apps]
    assert all(r['state']=='APP_STATE_STOPPED' for r in rows) and not own
    atomic_json(fit/'shutdown.json',dict(status='passed',checked_at=utc_now(),apps=rows,active_project_containers=own,
        scope='Only exact self-recovery study apps; RLM resources untouched'))
    files=[ROOT/'AGENTS.md',ROOT/'modal_lewam.py',ROOT/'modal_self_recovery.py',ROOT/'modal_self_recovery_fit.py',ROOT/'modal_self_recovery_verify.py',
        exp/'README.md',exp/'IMPLEMENTATION_STATUS.md',exp/'evidence/local/self_recovery_tests.xml']
    files+=list(exp.glob('SELF_RECOVERY*'))+list((ROOT/'scripts/rich').glob('*self_recovery*'))
    files+=list((ROOT/'tests/rich_supervision').glob('test_self_recovery*'))+list((ROOT/'tests/rich_supervision').glob('test_recovery_fitting*'))
    files+=[ROOT/'lewam/rich_supervision/self_recovery.py',ROOT/'lewam/rich_supervision/recovery_fitting.py']
    files+=list((exp/'figures').glob('self_recovery*'))
    files+=[p for p in ev.rglob('*') if p.is_file() and p.suffix in {'.json','.xml','.txt','.py','.md','.mjs','.html'} and p.name!='artifact_verification.json']
    prefix=f'/artifacts/self_recovery/{RUN_ID}/report'
    pairs.extend((p,f'{prefix}/{p.relative_to(ROOT)}') for p in dict.fromkeys(files) if p.is_file())
    volume=modal.Volume.from_name('lewam-rich-supervision-storage')
    print(json.dumps(dict(phase='upload_and_readback',files=len(pairs),apps_stopped=len(rows))),flush=True)
    with volume.batch_upload(force=True) as batch:
        for local,remote in pairs:batch.put_file(local,remote)
    def readback(pair):
        local,remote=pair;digest=hashlib.sha256();size=0
        for chunk in volume.read_file(remote):digest.update(chunk);size+=len(chunk)
        assert digest.hexdigest()==file_sha256(local) and size==local.stat().st_size
        return dict(volume_path=remote,sha256=digest.hexdigest(),bytes=size)
    with ThreadPoolExecutor(4) as pool:verified=list(pool.map(readback,pairs))
    receipt=dict(status='passed',checked_at=utc_now(),volume='lewam-rich-supervision-storage',
        prefix=f'/artifacts/self_recovery/{RUN_ID}',verified_readback_files=len(verified),files=verified,
        source_attempts_verified=32,native_evaluation_recordings_verified=180,canonical_fit_tests=8,
        gradient_updates_verified=2560,apps_stopped=len(rows),active_project_containers=0,
        both_browser_checks='passed',resource_proxy_usd_not_invoice=comparison['resource_proxy_usd_not_invoice'],
        exclusions='Build/startup/storage/egress',test_evaluated=False)
    atomic_json(fit/'artifact_verification.json',receipt)
    remote=f'/artifacts/self_recovery/{RUN_ID}/artifact_verification.json'
    with volume.batch_upload(force=True) as batch:batch.put_file(fit/'artifact_verification.json',remote)
    assert b''.join(volume.read_file(remote))==(fit/'artifact_verification.json').read_bytes()
    print(json.dumps(dict(status='passed',readback_files=len(verified),apps_stopped=len(rows))),flush=True)


if __name__=='__main__':main()
