"""Source-dependent fresh-set preparation and zero-update native objective preflight."""
import json,os,subprocess,sys,time
os.environ['LEWAM_RUNTIME_MINIMAL']='1'
from modal_lewam import ROOT,REMOTE,STORAGE,image,volume
import modal
from lewam.rich_supervision.rss_study import RUN_ID,output_root
from lewam.rich_supervision.provenance import atomic_json,file_sha256,utc_now,verify_source_snapshot
from lewam.rich_supervision.remote_runtime import run_logged
from lewam.rich_supervision.cloud_queue import claim_submission
app=modal.App('lewam-rss-native-engineering')
image=image.add_local_file(ROOT/'modal_lewam.py','/root/modal_lewam.py')
image=image.add_local_file(ROOT/'experiments/rich_supervision/RSS_FITTING_RUN.md',str(REMOTE/'experiments/rich_supervision/RSS_FITTING_RUN.md'))


def execute(label,provenance):
    out=output_root(STORAGE)/('fresh-evaluation-v1' if label=='fresh' else 'engineering-v1');out.mkdir(parents=True,exist_ok=True)
    with (out/'started.json').open('x') as h:json.dump(dict(owner=modal.current_function_call_id(),created_at=utc_now(),provenance=provenance),h,indent=2)
    volume.commit();tick=time.monotonic();error=None
    try:
        checked=verify_source_snapshot(REMOTE,REMOTE/'experiments/rich_supervision/evidence/phase0/upstream_snapshot.json')
        atomic_json(out/'protected_source.json',checked);assert checked['status']=='passed'
        for name,sha in provenance['sources'].items():
            if not name.startswith('modal_'):assert file_sha256(REMOTE/name)==sha,name
        script='prepare_rss_evaluation' if label=='fresh' else 'check_rss_parity';limit=1140 if label=='fresh' else 840
        result=run_logged([sys.executable,'scripts/rich/'+script+'.py','--storage',str(STORAGE)],root=REMOTE,output=out,name='execution',timeout=limit,commit=volume.commit)
        assert result['status']=='passed',result
        report=json.loads((out/('manifest.json' if label=='fresh' else 'parity.json')).read_text());assert report['status']=='passed'
        status='passed'
    except Exception as exc:status='failed';error=f'{type(exc).__name__}: {exc}'
    record=dict(status=status,label=label,error=error,seconds=time.monotonic()-tick,completed_at=utc_now(),optimizer_updates=0)
    atomic_json(out/'status.json',record);volume.commit();return record


@app.function(image=image,cpu=(8,8),memory=(16384,16384),volumes={str(STORAGE):volume},timeout=1200,startup_timeout=600,retries=0,max_containers=1,single_use_containers=True,scaledown_window=2)
def fresh(provenance):
    os.environ['MUJOCO_GL']='osmesa';os.environ['PYOPENGL_PLATFORM']='osmesa'
    return execute('fresh',provenance)


@app.function(image=image,gpu='L40S',cpu=(8,8),memory=(98304,98304),volumes={str(STORAGE):volume},timeout=900,startup_timeout=600,retries=0,max_containers=1,single_use_containers=True,scaledown_window=2)
def parity(provenance):return execute('parity',provenance)


@app.function(image=image,cpu=(1,1),memory=(2048,2048),volumes={str(STORAGE):volume},timeout=11580,startup_timeout=600,retries=0,max_containers=1,single_use_containers=True,scaledown_window=2)
def controller(source_call,provenance):
    ledger=modal.Dict.from_name('lewam-'+RUN_ID,create_if_missing=True);owner=modal.current_function_call_id()
    ledger.put('engineering_owner_v1',owner,skip_if_exists=True);assert ledger.get('engineering_owner_v1')==owner
    out=output_root(STORAGE)/'engineering-controller-v1';out.mkdir(parents=True,exist_ok=True);calls=[];error=None
    try:
        source=modal.FunctionCall.from_id(source_call).get(timeout=8100);assert source['status']=='ready_for_human_review',source
        volume.reload()
        for label,function,limit in [('fresh',fresh,1800),('parity',parity,1500)]:
            claim=claim_submission(ledger,'engineering-v1:'+label,lambda:function.spawn(provenance),time.time,limit)
            calls.append(dict(label=label,call_id=claim['call_id']));atomic_json(out/'calls.json',calls);volume.commit()
            result=modal.FunctionCall.from_id(claim['call_id']).get(timeout=max(1,claim['deadline']-time.time()));assert result['status']=='passed',result
            volume.reload()
        status='passed_pending_human_review'
    except Exception as exc:status='failed';error=f'{type(exc).__name__}: {exc}'
    record=dict(status=status,error=error,calls=calls,completed_at=utc_now(),optimizer_updates=0,policy_fitting_submitted=False,confirmation_evaluations=0)
    atomic_json(out/'summary.json',record);volume.commit();return record


@app.local_entrypoint()
def main():
    ev=ROOT/'experiments/rich_supervision/evidence/modal'/RUN_ID;budget=json.loads((ev/'budget.json').read_text())
    assert 'native-engineering-v1' in budget['entries']
    names=['modal_rss_engineering.py','scripts/rich/check_rss_parity.py','scripts/rich/prepare_rss_evaluation.py',
        'lewam/rich_supervision/rss_training.py','lewam/rich_supervision/rss_fitting.py','experiments/rich_supervision/RSS_FITTING_RUN.md']
    head=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip()
    assert not subprocess.check_output(['git','status','--porcelain','--',*names],cwd=ROOT,text=True).strip()
    assert subprocess.check_output(['git','ls-remote','origin','refs/heads/main'],cwd=ROOT,text=True).split()[0]==head
    provenance=dict(git_head=head,sources={name:file_sha256(ROOT/name) for name in names})
    source=json.loads((ev/'call_recovery_controller_v1.json').read_text())
    ledger=modal.Dict.from_name('lewam-'+RUN_ID,create_if_missing=True)
    claim=claim_submission(ledger,'engineering-controller-v1',lambda:controller.spawn(source['call_id'],provenance),time.time,12180)
    receipt=dict(app_id=app.app_id,call_id=claim['call_id'],source_call=source['call_id'],created_at=utc_now(),**provenance)
    path=ev/'call_engineering_controller_v1.json'
    if path.exists():assert json.loads(path.read_text())['call_id']==claim['call_id']
    else:atomic_json(path,receipt)
    print(json.dumps(receipt,indent=2),flush=True)
