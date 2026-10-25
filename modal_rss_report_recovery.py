"""CPU-only verification/report recovery from finished locked RSS outcomes. No ML."""
import json,os,subprocess,sys,time
os.environ['LEWAM_RUNTIME_MINIMAL']='1'
from modal_lewam import ROOT,REMOTE,STORAGE,image,volume
import modal
from lewam.rich_supervision.rss_study import RUN_ID,output_root
from lewam.rich_supervision.provenance import atomic_json,file_sha256,utc_now,verify_source_snapshot
from lewam.rich_supervision.remote_runtime import run_logged
from lewam.rich_supervision.cloud_queue import claim_submission
app=modal.App('lewam-rss-report-recovery')
image=image.add_local_file(ROOT/'modal_lewam.py','/root/modal_lewam.py')


@app.function(image=image,cpu=(8,8),memory=(16384,16384),volumes={str(STORAGE):volume},timeout=3600,startup_timeout=600,retries=0,max_containers=1,single_use_containers=True,scaledown_window=2)
def report(provenance):
    os.environ['MUJOCO_GL']='osmesa';os.environ['PYOPENGL_PLATFORM']='osmesa'
    root=output_root(STORAGE);out=root/'report-recovery-v1';out.mkdir(parents=True,exist_ok=False)
    atomic_json(out/'started.json',dict(provenance=provenance,owner=modal.current_function_call_id(),started_at=utc_now()));volume.commit()
    tick=time.monotonic()
    try:
        protected=verify_source_snapshot(REMOTE,REMOTE/'experiments/rich_supervision/evidence/phase0/upstream_snapshot.json');assert protected['status']=='passed';atomic_json(out/'protected_source.json',protected)
        for name,sha in provenance['sources'].items():
            if not name.startswith('modal_'):assert file_sha256(REMOTE/name)==sha
        failure=json.loads((root/'confirmation-evals-controller-v1/summary.json').read_text());assert failure['status']=='failed' and failure['calls'][-1]['stage']=='final_report'
        lock_path=root/'final_lock.json';lock=json.loads(lock_path.read_text());assert lock['status']=='locked'
        before={str(lock_path.relative_to(STORAGE)):file_sha256(lock_path)}
        count=0
        for key,model in lock['models'].items():
            for noise in (9107001,9107002):
                path=root/'evaluations'/f'confirmation_{key}_p{model["passes"]}_n{noise}'/'outcome.json'
                data=json.loads(path.read_text());assert data['status']=='passed' and data['episodes']==50 and data['checkpoint_sha256']==model['checkpoint_sha256']
                before[str(path.relative_to(STORAGE))]=file_sha256(path);count+=len(data['records'])
        assert count==1900
        atomic_json(out/'immutable_outcomes.json',before)
        result=run_logged([sys.executable,'scripts/rich/report_rss_results.py','--storage',str(STORAGE)],root=REMOTE,output=out,name='report',timeout=3480,commit=volume.commit);assert result['status']=='passed',result
        for name,sha in before.items():assert file_sha256(STORAGE/name)==sha
        published=json.loads((root/'publication/results.json').read_text());assert published['status']=='passed' and published['verified_recordings']==published['native_final_checks']==1900
        record=dict(status='ml_complete_report_pending_local_readback',seconds=time.monotonic()-tick,completed_at=utc_now(),
            verified_recordings=1900,native_final_checks=1900,publication_manifest_sha256=file_sha256(root/'publication/archive_manifest.json'),
            immutable_outcomes_sha256=file_sha256(out/'immutable_outcomes.json'),optimizer_updates=0,policy_inference_calls=0)
    except Exception as exc:record=dict(status='failed',error=f'{type(exc).__name__}: {exc}',seconds=time.monotonic()-tick,completed_at=utc_now(),optimizer_updates=0,policy_inference_calls=0)
    atomic_json(out/'summary.json',record);volume.commit();return record


@app.local_entrypoint()
def main():
    ev=ROOT/'experiments/rich_supervision/evidence/modal'/RUN_ID;budget=json.loads((ev/'budget.json').read_text());assert 'report-recovery-v1' in budget['entries']
    names=['modal_rss_report_recovery.py','scripts/rich/report_rss_results.py','scripts/rich/rss_inference.html','lewam/rich_supervision/rss_metrics.py','lewam/rich_supervision/square_corrections.py','lewam/rich_supervision/square_runtime.py']
    head=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip()
    assert not subprocess.check_output(['git','status','--porcelain','--',*names],cwd=ROOT,text=True).strip()
    assert subprocess.check_output(['git','ls-remote','origin','refs/heads/main'],cwd=ROOT,text=True).split()[0]==head
    provenance=dict(git_head=head,sources={name:file_sha256(ROOT/name) for name in names})
    ledger=modal.Dict.from_name('lewam-'+RUN_ID,create_if_missing=True)
    claim=claim_submission(ledger,'report-recovery-v1',lambda:report.spawn(provenance),time.time,4200)
    receipt=dict(app_id=app.app_id,call_id=claim['call_id'],created_at=utc_now(),**provenance)
    path=ev/'call_report_recovery_v1.json';assert not path.exists();atomic_json(path,receipt);print(json.dumps(receipt,indent=2),flush=True)
