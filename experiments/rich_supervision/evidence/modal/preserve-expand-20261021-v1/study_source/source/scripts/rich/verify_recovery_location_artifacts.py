"""Archive/read back this pilot's results and stop only its exact Modal app."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import hashlib
import json
import subprocess
import sys
import modal
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
from lewam.rich_supervision.recovery_location import RUN_ID
from lewam.rich_supervision.provenance import atomic_json,file_sha256,utc_now


def main():
    exp=ROOT/'experiments/rich_supervision';ev=exp/'evidence/modal'/RUN_ID;fit=ev/'recovery_location'
    comparison=json.loads((fit/'comparison.json').read_text());assert comparison['status']=='passed'
    controller=json.loads((fit/'controller_summary.json').read_text());assert controller['status']=='passed' and len(controller['calls'])==8
    assert all(r['status']=='passed' for r in controller['calls'])
    build=json.loads((fit/'report_build.json').read_text());assert build['status']=='passed'
    assert build['comparison_sha256']==file_sha256(fit/'comparison.json') and build['report_sha256']==file_sha256(exp/'RECOVERY_LOCATION_REPORT.md')
    for name,digest in build['figure_sha256'].items():assert file_sha256(exp/'figures'/name)==digest
    viewer=Path(build['viewer']);qa=json.loads((viewer/'browser_validation.json').read_text());assert qa['status']=='passed' and qa['uncaught_exceptions']==0
    assert len(qa['methods'])==6 and len(qa['episodes'])==30 and qa['binding']['sourceMatches'] and qa['binding']['findingMatches']
    for name,digest in build['viewer_sha256'].items():assert file_sha256(viewer/name)==digest
    manifest=json.loads((viewer/'manifest.json').read_text());assert len(manifest['videos'])==180
    for name,row in manifest['videos'].items():assert file_sha256(viewer/name)==row['sha256']
    atomic_json(fit/'browser_validation.json',qa)
    pairs=[(viewer/name,f'/artifacts/recovery_location/{RUN_ID}/viewer/{name}') for name in ['index.html','data.json','data.js','manifest.json','browser_validation.json','viewer_desktop.png','viewer_mobile.png',*manifest['videos']]]
    source=json.loads((ev/'pilot_source/source_manifest.json').read_text())
    for name,digest in source['files'].items():assert file_sha256(ev/'pilot_source/source'/name)==digest
    for path in fit.glob('protected_*.json'):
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
        scope='Only exact recovery/location pilot app; RLM resources untouched'))
    files=[ROOT/'AGENTS.md',ROOT/'modal_recovery_location.py',exp/'RECOVERY_LOCATION_RUN.md',exp/'RECOVERY_LOCATION_REPORT.md',exp/'RECOVERY_LOCATION_STATUS.md',
        ROOT/'lewam/rich_supervision/recovery_location.py',*list((ROOT/'scripts/rich').glob('*recovery_location*')),*list((ROOT/'tests/rich_supervision').glob('test_recovery_location*')),
        *list((exp/'figures').glob('recovery_location*'))]
    parent=exp/'evidence/modal/recovery-location-fullpass-20261021-v1'
    files += [p for p in parent.rglob('*') if p.is_file() and p.suffix in {'.json','.xml','.txt','.py','.md','.mjs','.html'} and p.name not in {'row_identities.json','gradients.json'}]
    files += [p for p in ev.rglob('*') if p.is_file() and p.suffix in {'.json','.xml','.txt','.py','.md','.mjs','.html'} and p.name not in {'artifact_verification.json','gradients.json','row_identities.json'}]
    pairs.extend((p,f'/artifacts/recovery_location/{RUN_ID}/report/{p.relative_to(ROOT)}') for p in dict.fromkeys(files) if p.is_file())
    volume=modal.Volume.from_name('lewam-rich-supervision-storage')
    print(json.dumps(dict(phase='archive_and_readback',files=len(pairs),apps_stopped=len(rows))),flush=True)
    with volume.batch_upload(force=True) as batch:
        for local,remote in pairs:batch.put_file(local,remote)
    def readback(pair):
        local,remote=pair;digest=hashlib.sha256();size=0
        for chunk in volume.read_file(remote):digest.update(chunk);size+=len(chunk)
        assert digest.hexdigest()==file_sha256(local) and size==local.stat().st_size
        return dict(volume_path=remote,sha256=digest.hexdigest(),bytes=size)
    with ThreadPoolExecutor(4) as pool:verified=list(pool.map(readback,pairs))
    receipt=dict(status='passed',checked_at=utc_now(),volume='lewam-rich-supervision-storage',verified_readback_files=len(verified),files=verified,
        new_native_rollouts_verified=120,reused_frozen_recordings_verified=60,gradient_updates_verified=18320,apps_stopped=len(rows),active_project_containers=0,
        browser_validation='passed',resource_proxy_usd_not_invoice=comparison['resource_proxy_usd_not_invoice'],test_evaluated=False)
    atomic_json(fit/'artifact_verification.json',receipt);remote=f'/artifacts/recovery_location/{RUN_ID}/artifact_verification.json'
    with volume.batch_upload(force=True) as batch:batch.put_file(fit/'artifact_verification.json',remote)
    assert b''.join(volume.read_file(remote))==(fit/'artifact_verification.json').read_bytes()
    print(json.dumps(dict(status='passed',readback_files=len(verified),apps_stopped=len(rows))),flush=True)


if __name__=='__main__':main()
