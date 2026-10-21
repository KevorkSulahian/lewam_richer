"""Verify reports/playback, archive/read back every artifact, stop exact own apps."""
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import subprocess
import sys
import modal
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
from lewam.rich_supervision.preservation_study import RUN_ID
from lewam.rich_supervision.provenance import atomic_json,file_sha256,utc_now


def main():
    exp=ROOT/'experiments/rich_supervision';ev=exp/'evidence/modal'/RUN_ID
    comp=json.loads((ev/'comparison.json').read_text());build=json.loads((ev/'report_build.json').read_text())
    assert comp['status']==build['status']=='passed' and build['comparison_sha256']==file_sha256(ev/'comparison.json')
    assert build['report_sha256']==file_sha256(exp/'PRESERVATION_EXPANSION_REPORT.md')
    for name,digest in build['figure_sha256'].items():assert file_sha256(exp/'figures'/name)==digest
    pairs=[]
    for kind,key,count,methods,episodes in [('native','viewer',comp['new_native_rollouts']+180,len(comp['methods']),30),('sources','sources_viewer',160,4,40)]:
        viewer=Path(build[key]);manifest=json.loads((viewer/'manifest.json').read_text());assert len(manifest['videos'])==count
        qa=json.loads((viewer/'browser_validation.json').read_text());assert qa['status']=='passed' and qa['uncaught_exceptions']==0
        assert qa['binding']['sourceMatches'] and qa['binding']['findingMatches'] and len(qa['methods'])==methods and len(qa['episodes'])==episodes
        atomic_json(ev/f'browser_{kind}.json',qa)
        for name,row in manifest['videos'].items():assert file_sha256(viewer/name)==row['sha256']
        for name in ['index.html','data.json','data.js','manifest.json','browser_validation.json','viewer_desktop.png','viewer_mobile.png',*manifest['videos']]:pairs.append((viewer/name,f'/artifacts/preservation/{RUN_ID}/{kind}_viewer/{name}'))
    for folder in ev.glob('*_source'):
        manifest=json.loads((folder/'source_manifest.json').read_text())
        for name,digest in manifest['files'].items():assert file_sha256(folder/'source'/name)==digest
    for path in ev.glob('protected_*.json'):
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
    containers=json.loads(subprocess.check_output([sys.executable,'-m','modal','container','list','--json'],text=True));own=[r for r in containers if r['app_id'] in apps]
    assert all(r['state']=='APP_STATE_STOPPED' for r in rows) and not own
    atomic_json(ev/'shutdown.json',dict(status='passed',checked_at=utc_now(),apps=rows,active_project_containers=own,scope='Only exact preservation study apps; RLM untouched'))
    files=[ROOT/'AGENTS.md',ROOT/'modal_lewam.py',ROOT/'modal_preservation_study.py',ROOT/'scripts/rich/train_recovery_location.py',ROOT/'lewam/rich_supervision/preservation_study.py',
        *list(exp.glob('PRESERVATION*')),*list((ROOT/'scripts/rich').glob('*preservation*')),*list((ROOT/'tests/rich_supervision').glob('test_preservation*')),*list((exp/'figures').glob('preservation*'))]
    files += [p for p in ev.rglob('*') if p.is_file() and p.suffix in {'.json','.xml','.txt','.md','.py','.mjs','.html'} and p.name not in {'artifact_verification.json','gradients.json','row_identities.json'} and not p.name.endswith('_noise.json')]
    pairs.extend((p,f'/artifacts/preservation/{RUN_ID}/report/{p.relative_to(ROOT)}') for p in dict.fromkeys(files) if p.is_file())
    v=modal.Volume.from_name('lewam-rich-supervision-storage');print(json.dumps(dict(phase='archive_readback',files=len(pairs),apps_stopped=len(rows))),flush=True)
    with v.batch_upload(force=True) as batch:
        for local,remote in pairs:batch.put_file(local,remote)
    def readback(pair):
        local,remote=pair;digest=hashlib.sha256();size=0
        for chunk in v.read_file(remote):digest.update(chunk);size+=len(chunk)
        assert digest.hexdigest()==file_sha256(local) and size==local.stat().st_size
        return dict(volume_path=remote,sha256=digest.hexdigest(),bytes=size)
    with ThreadPoolExecutor(4) as pool:verified=list(pool.map(readback,pairs))
    receipt=dict(status='passed',checked_at=utc_now(),verified_readback_files=len(verified),files=verified,apps_stopped=len(rows),active_project_containers=0,
        native_recordings=comp['new_native_rollouts']+180,new_source_recordings=160,new_fits=len(comp['fit_entries']),controller_status=comp['controller_status'],test_evaluated=False)
    atomic_json(ev/'artifact_verification.json',receipt);remote=f'/artifacts/preservation/{RUN_ID}/artifact_verification.json'
    with v.batch_upload(force=True) as batch:batch.put_file(ev/'artifact_verification.json',remote)
    assert b''.join(v.read_file(remote))==(ev/'artifact_verification.json').read_bytes()
    print(json.dumps(dict(status='passed',readback_files=len(verified))),flush=True)


if __name__=='__main__':main()
