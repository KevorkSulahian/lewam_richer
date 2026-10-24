"""Verify/archive both owned renderer preflights, then stop exactly their apps."""
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import argparse,json,sys,time
from datetime import datetime
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
from lewam.rich_supervision.rss_study import RUN_ID
from lewam.rich_supervision.provenance import atomic_json,file_sha256,utc_now
from lewam.rich_supervision.rss_artifacts import archive_receipt
from lewam.rich_supervision.rss_lifecycle import stop_owned_apps
EV=ROOT/'experiments/rich_supervision/evidence/modal'/RUN_ID
ART=ROOT.parent/'artifacts/rss_progress';REMOTE='/results/rich_supervision/modal/'+RUN_ID


def main():
    import modal
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--wait',action='store_true');a=p.parse_args()
    owners=[json.loads((EV/name).read_text()) for name in ('call_renderer_diagnostic_v1.json','call_renderer_native_v1.json')]
    results=[]
    for owner in owners:
        while True:
            try:result=modal.FunctionCall.from_id(owner['call_id']).get(timeout=0);break
            except (TimeoutError,modal.exception.TimeoutError):
                if not a.wait:raise SystemExit('Owned renderer check still running')
                assert time.time()<datetime.fromisoformat(owner['created_at']).timestamp()+1560,'Renderer bound exceeded; inspect before any resubmission'
                time.sleep(15)
        results.append(result)
    volume=modal.Volume.from_name('lewam-rich-supervision-storage')
    names=['summary.json','started.json','egl_command.json','osmesa_command.json','egl.log','osmesa.log']
    names += [backend+'/'+name for backend in ('egl','osmesa') for name in ('summary.json','checks.json')]
    names += ['native-renderer-v1/'+name for name in ('started.json','summary.json','manifest.json','freeze_command.json','freeze.log')]
    def download(name):
        try:data=b''.join(volume.read_file(REMOTE+'/evaluation-repair-v1/'+name))
        except FileNotFoundError:return None
        dest=EV/'evaluation-repair-v1'/name;dest.parent.mkdir(parents=True,exist_ok=True);dest.write_bytes(data)
        return dict(path='evaluation-repair-v1/'+name,sha256=file_sha256(dest),bytes=len(data))
    with ThreadPoolExecutor(max_workers=4) as pool:files=[r for r in pool.map(download,names) if r]
    states=stop_owned_apps([o['app_id'] for o in owners]);passed=all(r['status']=='passed' for r in results)
    record=dict(status='passed' if passed else 'failed',completed_at=utc_now(),results=results,files=files,app_states=states,active_own_containers=0,policy_inference_calls=0,optimizer_updates=0)
    temporary=ART/'renderer_readback.json';atomic_json(temporary,record)
    proof=archive_receipt(volume,temporary,REMOTE)
    atomic_json(EV/'renderer_readback.json',record);atomic_json(EV/'renderer_readback_archive.json',proof)
    print(json.dumps(record,indent=2),flush=True)
    if not passed:raise SystemExit('Renderer check failed; no evaluation or fit submitted')


if __name__=='__main__':main()
