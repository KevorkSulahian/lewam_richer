"""Single-use900s CPU wiring check; requires explicit unconsumed approval. No GPU/fit/eval."""
import json,os,subprocess,sys,time
os.environ['LEWAM_RUNTIME_MINIMAL']='1'
from modal_lewam import ROOT,REMOTE,STORAGE,image,volume
import modal
from lewam.rich_supervision.provenance import atomic_json,file_sha256,utc_now,verify_source_snapshot
from lewam.rich_supervision.cloud_queue import claim_submission
from lewam.rich_supervision.remote_runtime import run_logged
APPROVAL=ROOT/'experiments/rich_supervision/STATE_INFORMATION_PREFLIGHT_APPROVAL.json'
RUN='state-information-preflight-v1'
app=modal.App('lewam-state-information-preflight')
image=image.add_local_file(ROOT/'modal_lewam.py','/root/modal_lewam.py')


@app.function(image=image,cpu=(8,8),memory=(16384,16384),volumes={str(STORAGE):volume},timeout=900,startup_timeout=600,retries=0,max_containers=1,single_use_containers=True,scaledown_window=2)
def preflight(provenance):
    os.environ['MUJOCO_GL']='osmesa';os.environ['PYOPENGL_PLATFORM']='osmesa'
    out=STORAGE/'results/rich_supervision/modal'/RUN;out.mkdir(parents=True,exist_ok=False)
    atomic_json(out/'started.json',dict(provenance=provenance,owner=modal.current_function_call_id(),created_at=utc_now()));volume.commit()
    try:
        protected=verify_source_snapshot(REMOTE,REMOTE/'experiments/rich_supervision/evidence/phase0/upstream_snapshot.json');assert protected['status']=='passed';atomic_json(out/'protected_source.json',protected)
        for name,sha in provenance['sources'].items():
            if not name.startswith('modal_'):assert file_sha256(REMOTE/name)==sha
        result=run_logged([sys.executable,'scripts/rich/check_state_information.py','--storage',str(STORAGE),'--output',str(out/'wiring.json')],root=REMOTE,output=out,name='wiring',timeout=840,commit=volume.commit)
        assert result['status']=='passed',result
        checks=json.loads((out/'wiring.json').read_text());assert checks['status']=='passed_native_cpu_wiring_only'
        record=dict(status='passed_native_cpu_wiring_only',created_at=utc_now(),optimizer_updates=0,closed_loop_rollouts=0,gpu_requested=False)
    except Exception as exc:record=dict(status='failed',error=f'{type(exc).__name__}: {exc}',created_at=utc_now(),optimizer_updates=0,closed_loop_rollouts=0,gpu_requested=False)
    atomic_json(out/'summary.json',record);volume.commit();return record


@app.local_entrypoint()
def main():
    # This intentionally fails before submission until a real new budget decision.
    assert APPROVAL.exists(),'Paid compute is on hold; explicit new $0.25 CPU-preflight approval is required'
    approved=json.loads(APPROVAL.read_text());assert approved.get('user_explicitly_approved') is True and approved.get('run_id')==RUN
    assert approved.get('budget_usd')==.25 and approved.get('cpu_only') is True
    assert approved.get('status','approved')=='approved','This one-run allowance is already consumed'
    names=['modal_state_information_preflight.py','scripts/rich/check_state_information.py','lewam/rich_supervision/state_information.py','lewam/rich_supervision/state_conditioning.py']
    head=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip()
    assert not subprocess.check_output(['git','status','--porcelain','--',*names],cwd=ROOT,text=True).strip()
    assert subprocess.check_output(['git','ls-remote','origin','refs/heads/main'],cwd=ROOT,text=True).split()[0]==head
    provenance=dict(git_head=head,sources={name:file_sha256(ROOT/name) for name in names},approval=approved)
    ledger=modal.Dict.from_name('lewam-'+RUN,create_if_missing=True)
    claim=claim_submission(ledger,RUN,lambda:preflight.spawn(provenance),time.time,1500)
    ev=ROOT/'experiments/rich_supervision/evidence/modal'/RUN
    atomic_json(ev/'call_preflight_v1.json',dict(app_id=app.app_id,call_id=claim['call_id'],created_at=utc_now(),**provenance))


if __name__=='__main__':pass
