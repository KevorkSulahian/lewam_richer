"""Read back owned no-update native checks; preserve failures and stop exact apps."""
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import argparse,json,subprocess,sys,time
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
from lewam.rich_supervision.rss_study import RUN_ID
from lewam.rich_supervision.rss_fitting import EVALUATION_DIR,ENGINEERING_DIR
from lewam.rich_supervision.provenance import atomic_json,file_sha256,utc_now
EV=ROOT/'experiments/rich_supervision/evidence/modal'/RUN_ID
REMOTE='/results/rich_supervision/modal/'+RUN_ID


def main():
    import modal
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--wait',action='store_true');a=p.parse_args()
    owner=json.loads((EV/'call_engineering_repair_v2.json').read_text());volume=modal.Volume.from_name('lewam-rich-supervision-storage')
    while True:
        try:result=modal.FunctionCall.from_id(owner['call_id']).get(timeout=0);break
        except (TimeoutError,modal.exception.TimeoutError):
            if not a.wait:raise SystemExit('Owned native checks still running')
            time.sleep(15)
    groups={'engineering-repair-controller-v2':['summary.json','calls.json'],
        ENGINEERING_DIR:['status.json','started.json','parity.json','gradient_comparison.json','execution_command.json','execution.log','protected_source.json'],
        EVALUATION_DIR:['manifest.json','development.json','confirmation.json','canonicalization.json','cross_runtime.json','status.json','started.json','execution_command.json','execution.log','cross_runtime_command.json','cross_runtime.log','protected_source.json']}
    def get(item):
        stage,name=item
        try:data=b''.join(volume.read_file(REMOTE+'/'+stage+'/'+name))
        except FileNotFoundError:return None
        dest=EV/stage/name;dest.parent.mkdir(parents=True,exist_ok=True);dest.write_bytes(data)
        return dict(path=stage+'/'+name,sha256=file_sha256(dest),bytes=len(data))
    with ThreadPoolExecutor(max_workers=4) as pool:files=[r for r in pool.map(get,[(s,n) for s,names in groups.items() for n in names]) if r]
    passed=result['status']=='passed_pending_human_review'
    if passed:
        for path in (EV/ENGINEERING_DIR/'parity.json',EV/EVALUATION_DIR/'manifest.json',EV/EVALUATION_DIR/'cross_runtime.json'):
            assert json.loads(path.read_text())['status']=='passed'
    receipt=dict(status='passed' if passed else 'failed',result=result,files=files,readback_at=utc_now(),optimizer_updates=0,policy_rollouts=0)
    apps=sorted({json.loads((EV/name).read_text())['app_id'] for name in ('call_engineering_controller_v1.json','call_engineering_repair_v1.json','call_engineering_repair_v2.json') if (EV/name).exists()})
    from lewam.rich_supervision.rss_lifecycle import stop_owned_apps
    states=stop_owned_apps(apps)
    receipt.update(archive_readback=True,stopped_exact_apps=apps,app_states=states,active_own_containers=0)
    from lewam.rich_supervision.rss_artifacts import archive_receipt
    temporary=ROOT.parent/'artifacts/rss_progress/engineering_readback_v2.json';atomic_json(temporary,receipt)
    archive=archive_receipt(volume,temporary,REMOTE)
    local=EV/'engineering_readback_v2.json';atomic_json(local,receipt)
    atomic_json(EV/'engineering_readback_v2_archive.json',archive)
    print(json.dumps(receipt,indent=2),flush=True)
    if not passed:raise SystemExit('Native gate failed; no fitting submitted')


if __name__=='__main__':main()
