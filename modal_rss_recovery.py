"""Versioned214-case preservation, remaining26 collection, then independent CPU audit."""
import json,os,subprocess,sys,time
os.environ['LEWAM_RUNTIME_MINIMAL']='1'
from modal_lewam import ROOT,REMOTE,STORAGE,image,volume
import modal
from lewam.rich_supervision.rss_study import RUN_ID,output_root
from lewam.rich_supervision.provenance import atomic_json,file_sha256,utc_now,verify_source_snapshot
from lewam.rich_supervision.remote_runtime import run_logged
from lewam.rich_supervision.cloud_queue import claim_submission
app=modal.App('lewam-rss-source-recovery')
contract=ROOT/'experiments/rich_supervision/RSS_RECOVERY_RUN.md'
spec_path=ROOT/'experiments/rich_supervision/evidence/modal'/RUN_ID/'recovery_contract.json'
image=image.add_local_file(ROOT/'modal_lewam.py','/root/modal_lewam.py').add_local_file(contract,str(REMOTE/'experiments/rich_supervision/RSS_RECOVERY_RUN.md'))
image=image.add_local_file(spec_path,'/root/rss_recovery_contract.json')


def execute(label,provenance):
    out=output_root(STORAGE)/('recovery-v1' if label=='recover' else 'preparation-v1');out.mkdir(parents=True,exist_ok=True)
    with (out/'started.json').open('x') as handle:json.dump(dict(created_at=utc_now(),owner=modal.current_function_call_id(),provenance=provenance),handle,indent=2)
    volume.commit();tick=time.monotonic();error=None
    try:
        checked=verify_source_snapshot(REMOTE,REMOTE/'experiments/rich_supervision/evidence/phase0/upstream_snapshot.json')
        atomic_json(out/'protected_source.json',checked);assert checked['status']=='passed'
        for name,sha in provenance['sources'].items():
            if name.startswith('modal_'):continue
            path=REMOTE/name
            if name.endswith('recovery_contract.json'):path=__import__('pathlib').Path('/root/rss_recovery_contract.json')
            assert file_sha256(path)==sha,name
        script='recover_rss_collection' if label=='recover' else 'prepare_rss_corrections'
        args=['--contract','/root/rss_recovery_contract.json'] if label=='recover' else []
        result=run_logged([sys.executable,'scripts/rich/'+script+'.py','--storage',str(STORAGE),*args],
            root=REMOTE,output=out,name='execution',timeout=3500 if label=='recover' else 2340,commit=volume.commit)
        assert result['status']=='passed',result
        if label=='recover':assert json.loads((out/'summary.json').read_text())['status']=='passed'
        else:assert json.loads((out/'manifest.json').read_text())['status']=='passed'
        status='passed'
    except Exception as exc:status='failed';error=f'{type(exc).__name__}: {exc}'
    record=dict(status=status,label=label,error=error,seconds=time.monotonic()-tick,completed_at=utc_now(),test_access=False,policy_fitting_submitted=False)
    atomic_json(out/'status.json',record);volume.commit();return record


@app.function(image=image,gpu='L40S',cpu=(8,8),memory=(98304,98304),volumes={str(STORAGE):volume},timeout=3600,startup_timeout=600,retries=0,max_containers=1,single_use_containers=True,scaledown_window=2)
def recover(provenance):return execute('recover',provenance)


@app.function(image=image,cpu=(8,8),memory=(16384,16384),volumes={str(STORAGE):volume},timeout=2400,startup_timeout=600,retries=0,max_containers=1,single_use_containers=True,scaledown_window=2)
def prepare(provenance):
    os.environ['MUJOCO_GL']='osmesa';os.environ['PYOPENGL_PLATFORM']='osmesa'
    return execute('prepare',provenance)


@app.function(image=image,cpu=(1,1),memory=(2048,2048),volumes={str(STORAGE):volume},timeout=7380,startup_timeout=600,retries=0,max_containers=1,single_use_containers=True,scaledown_window=2)
def controller(provenance,budget):
    ledger=modal.Dict.from_name('lewam-'+RUN_ID,create_if_missing=True)
    owner=modal.current_function_call_id();ledger.put('recovery_owner_v1',owner,skip_if_exists=True);assert ledger.get('recovery_owner_v1')==owner
    out=output_root(STORAGE)/'recovery-controller-v1';out.mkdir(parents=True,exist_ok=True)
    atomic_json(out/'started.json',dict(owner=owner,created_at=utc_now(),provenance=provenance,budget=budget));volume.commit()
    error=None;calls=[]
    try:
        for label,function,limit in [('recover',recover,4200),('prepare',prepare,3000)]:
            claim=claim_submission(ledger,'recovery-v1:'+label,lambda:function.spawn(provenance),time.time,limit)
            calls.append(dict(label=label,call_id=claim['call_id']));atomic_json(out/'calls.json',calls);volume.commit()
            result=modal.FunctionCall.from_id(claim['call_id']).get(timeout=max(1,claim['deadline']-time.time()))
            assert result['status']=='passed',result
            volume.reload()
        status='ready_for_human_review'
    except Exception as exc:status='failed';error=f'{type(exc).__name__}: {exc}'
    record=dict(status=status,error=error,calls=calls,completed_at=utc_now(),no_policy_fit_submitted=True,no_test_access=True)
    atomic_json(out/'summary.json',record);volume.commit();return record


@app.local_entrypoint()
def main():
    ev=ROOT/'experiments/rich_supervision/evidence/modal'/RUN_ID;budget=json.loads((ev/'budget.json').read_text())
    assert 'recovery-and-audit-v1' in budget['entries']
    names=['modal_rss_recovery.py','scripts/rich/recover_rss_collection.py','scripts/rich/collect_rss_corrections.py',
        'lewam/rich_supervision/rss_reference.py','scripts/rich/prepare_rss_corrections.py','lewam/rich_supervision/rss_corrections.py',
        'experiments/rich_supervision/RSS_RECOVERY_RUN.md',str(spec_path.relative_to(ROOT))]
    head=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip()
    assert not subprocess.check_output(['git','status','--porcelain','--',*names],cwd=ROOT,text=True).strip()
    assert subprocess.check_output(['git','ls-remote','origin','refs/heads/main'],cwd=ROOT,text=True).split()[0]==head
    provenance=dict(git_head=head,sources={name:file_sha256(ROOT/name) for name in names})
    ledger=modal.Dict.from_name('lewam-'+RUN_ID,create_if_missing=True)
    claim=claim_submission(ledger,'recovery-controller-v1',lambda:controller.spawn(provenance,budget),time.time,7980)
    receipt=dict(app_id=app.app_id,call_id=claim['call_id'],created_at=utc_now(),wait_bound_seconds=7980,**provenance)
    path=ev/'call_recovery_controller_v1.json'
    if path.exists():assert json.loads(path.read_text())['call_id']==claim['call_id']
    else:atomic_json(path,receipt)
    print(json.dumps(receipt,indent=2),flush=True)
