"""Read/verify one owned CPU flexibility check, stop its exact app; never submits compute."""
from pathlib import Path
import argparse
import hashlib
import json
import sys
import time
from datetime import datetime
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
from lewam.rich_supervision.provenance import atomic_json,utc_now
from lewam.rich_supervision.state_flexibility_recovery import RUN_ID


def main():
    import modal
    from lewam.rich_supervision.rss_lifecycle import stop_owned_apps
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--wait',action='store_true')
    a=parser.parse_args()
    ev=ROOT/'experiments/rich_supervision/evidence/modal'/RUN_ID
    artifact=ROOT.parent/'artifacts/state_flexibility_recovery'
    owner=json.loads((ev/'call_flexibility_recovery_v1.json').read_text())
    deadline=datetime.fromisoformat(owner['created_at']).timestamp()+4260
    while True:
        try:
            result=modal.FunctionCall.from_id(owner['call_id']).get(timeout=0)
            break
        except (TimeoutError,modal.exception.TimeoutError):
            if not a.wait:raise SystemExit('Owned CPU call still running; no job submitted')
            if time.time()>deadline:
                result=dict(status='owned_deadline_exceeded_no_retry')
                break
            time.sleep(15)
        except Exception as exc:
            result=dict(status='remote_error_no_retry',error=f'{type(exc).__name__}: {exc}')
            break
    atomic_json(ev/'call_result.json',result)
    # Stop before download/reporting so local failures cannot keep this worker alive.
    states=stop_owned_apps([owner['app_id']])
    atomic_json(ev/'shutdown.json',dict(app_states=states,active_own_containers=0,checked_at=utc_now()))
    volume=modal.Volume.from_name('lewam-rich-supervision-storage')
    prefix='/results/rich_supervision/modal/'+RUN_ID
    receipts=[]
    persistent=[]
    for entry in volume.iterdir(prefix,recursive=True):
        name=entry.path.lstrip('/').removeprefix(prefix.lstrip('/')+'/')
        if name.endswith(('.npz','.pt')):
            persistent.append(dict(path=prefix+'/'+name,bytes=entry.size,hash_source='flexibility/data.json:cache_sha256 or recovery/*.json'))
        if not name.endswith(('.json','.log')) or name.startswith('readbacks/'):continue
        assert not Path(name).is_absolute() and '..' not in Path(name).parts
        assert entry.size<=2_000_000,'Unexpected large smoke artifact'
        data=b''.join(volume.read_file(prefix+'/'+name))
        assert len(data)==entry.size
        dest=(artifact if name.endswith('.log') else ev)/name
        dest.parent.mkdir(parents=True,exist_ok=True)
        dest.write_bytes(data)
        receipts.append(dict(path=name,bytes=len(data),sha256=hashlib.sha256(data).hexdigest()))
    assert any(r['path']=='started.json' for r in receipts)
    receipt=dict(status=result['status'],cloud_result=result,files=receipts,persistent_large_artifacts=persistent,
        app_states=states,active_own_containers=0,checked_at=utc_now(),budget_usd=.75,
        gpu_requested=False,closed_loop_rollouts=0,automatic_retry=False)
    atomic_json(ev/'readback.json',receipt)
    data=(ev/'readback.json').read_bytes()
    digest=hashlib.sha256(data).hexdigest()
    target=prefix+'/readbacks/readback_'+digest+'.json'
    with volume.batch_upload() as batch:
        batch.put_file(ev/'readback.json',target)
    assert b''.join(volume.read_file(target))==data
    atomic_json(ev/'readback_archive.json',dict(path=target,bytes=len(data),sha256=digest))
    approval_path=ROOT/'experiments/rich_supervision/STATE_FLEXIBILITY_RECOVERY_APPROVAL.json'
    approval=json.loads(approval_path.read_text())
    approval.update(status='consumed_complete' if result['status']=='complete_offline_flexibility_only' else 'consumed_failed_no_retry',
        completed_at=utc_now(),completed_call_id=owner['call_id'],new_spending_authorized=False)
    atomic_json(approval_path,approval)
    print(json.dumps(dict(result=result,files_verified=len(receipts),app_states=states,archive_sha256=digest)),flush=True)


if __name__=='__main__':main()
