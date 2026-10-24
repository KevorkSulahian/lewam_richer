"""Canonical XML/state fresh-set repair and first zero-update GPU parity run."""
import json,os,subprocess,sys,time
os.environ['LEWAM_RUNTIME_MINIMAL']='1'
from modal_lewam import ROOT,REMOTE,STORAGE,image,volume
import modal
from lewam.rich_supervision.rss_study import RUN_ID,output_root
from lewam.rich_supervision.rss_fitting import EVALUATION_DIR,ENGINEERING_DIR
from lewam.rich_supervision.provenance import atomic_json,file_sha256,utc_now,verify_source_snapshot
from lewam.rich_supervision.remote_runtime import run_logged
from lewam.rich_supervision.cloud_queue import claim_submission
app=modal.App('lewam-rss-engineering-canonical-repair')
image=image.add_local_file(ROOT/'modal_lewam.py','/root/modal_lewam.py')
image=image.add_local_file(ROOT/'experiments/rich_supervision/RSS_FITTING_RUN.md',str(REMOTE/'experiments/rich_supervision/RSS_FITTING_RUN.md'))


def execute(label,provenance):
    root=output_root(STORAGE);out=root/(EVALUATION_DIR if label=='fresh' else ENGINEERING_DIR);out.mkdir(parents=True,exist_ok=True)
    with (out/'started.json').open('x') as h:json.dump(dict(owner=modal.current_function_call_id(),provenance=provenance,created_at=utc_now()),h,indent=2)
    volume.commit();tick=time.monotonic();error=None
    try:
        assert json.loads((root/'preparation-v1/manifest.json').read_text())['status']=='passed'
        check=verify_source_snapshot(REMOTE,REMOTE/'experiments/rich_supervision/evidence/phase0/upstream_snapshot.json');atomic_json(out/'protected_source.json',check);assert check['status']=='passed'
        for name,sha in provenance['sources'].items():
            if not name.startswith('modal_'):assert file_sha256(REMOTE/name)==sha,name
        script='prepare_rss_evaluation' if label=='fresh' else 'check_rss_parity'
        result=run_logged([sys.executable,'scripts/rich/'+script+'.py','--storage',str(STORAGE)],root=REMOTE,output=out,name='execution',timeout=1440 if label=='fresh' else 840,commit=volume.commit)
        assert result['status']=='passed',result
        if label=='fresh':
            result=run_logged([sys.executable,'scripts/rich/check_rss_initializations.py','--storage',str(STORAGE)],root=REMOTE,output=out,name='cross_runtime',timeout=240,commit=volume.commit)
            assert result['status']=='passed',result
        report=json.loads((out/('manifest.json' if label=='fresh' else 'parity.json')).read_text());assert report['status']=='passed'
        status='passed'
    except Exception as exc:status='failed';error=f'{type(exc).__name__}: {exc}'
    record=dict(status=status,error=error,label=label,seconds=time.monotonic()-tick,optimizer_updates=0,policy_rollouts=0,completed_at=utc_now())
    atomic_json(out/'status.json',record);volume.commit();return record


@app.function(image=image,gpu='L40S',cpu=(8,8),memory=(98304,98304),volumes={str(STORAGE):volume},timeout=900,startup_timeout=600,retries=0,max_containers=1,single_use_containers=True,scaledown_window=2)
def parity(provenance):return execute('parity',provenance)


@app.function(image=image,cpu=(8,8),memory=(16384,16384),volumes={str(STORAGE):volume},timeout=1800,startup_timeout=600,retries=0,max_containers=1,single_use_containers=True,scaledown_window=2)
def fresh(provenance):
    os.environ['MUJOCO_GL']='osmesa';os.environ['PYOPENGL_PLATFORM']='osmesa'
    return execute('fresh',provenance)


@app.function(image=image,cpu=(1,1),memory=(2048,2048),volumes={str(STORAGE):volume},timeout=4200,startup_timeout=600,retries=0,max_containers=1,single_use_containers=True,scaledown_window=2)
def controller(provenance):
    root=output_root(STORAGE);out=root/'engineering-repair-controller-v2';out.mkdir(parents=True,exist_ok=True)
    ledger=modal.Dict.from_name('lewam-'+RUN_ID,create_if_missing=True);calls=[];error=None
    try:
        for label,fn,limit in [('parity',parity,1500),('fresh',fresh,2400)]:
            claim=claim_submission(ledger,'engineering-repair-v2:'+label,lambda:fn.spawn(provenance),time.time,limit)
            calls.append(dict(label=label,call_id=claim['call_id']));atomic_json(out/'calls.json',calls);volume.commit()
            result=modal.FunctionCall.from_id(claim['call_id']).get(timeout=max(1,claim['deadline']-time.time()))
            assert result['status']=='passed',result;volume.reload()
        status='passed_pending_human_review'
    except Exception as exc:status='failed';error=f'{type(exc).__name__}: {exc}'
    record=dict(status=status,error=error,calls=calls,optimizer_updates=0,policy_rollouts=0,completed_at=utc_now())
    atomic_json(out/'summary.json',record);volume.commit();return record


@app.local_entrypoint()
def main():
    ev=ROOT/'experiments/rich_supervision/evidence/modal'/RUN_ID;budget=json.loads((ev/'budget.json').read_text())
    assert 'gradient-engineering-repair-v2' in budget['entries']
    names=['modal_rss_engineering_repair.py','scripts/rich/prepare_rss_evaluation.py','scripts/rich/check_rss_initializations.py',
        'scripts/rich/check_rss_parity.py','lewam/rich_supervision/rss_training.py','lewam/rich_supervision/rss_fitting.py','experiments/rich_supervision/RSS_FITTING_RUN.md']
    head=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip()
    assert not subprocess.check_output(['git','status','--porcelain','--',*names],cwd=ROOT,text=True).strip()
    assert subprocess.check_output(['git','ls-remote','origin','refs/heads/main'],cwd=ROOT,text=True).split()[0]==head
    provenance=dict(git_head=head,sources={name:file_sha256(ROOT/name) for name in names})
    ledger=modal.Dict.from_name('lewam-'+RUN_ID,create_if_missing=True)
    claim=claim_submission(ledger,'engineering-repair-controller-v2',lambda:controller.spawn(provenance),time.time,4800)
    receipt=dict(app_id=app.app_id,call_id=claim['call_id'],created_at=utc_now(),**provenance)
    path=ev/'call_engineering_repair_v2.json'
    if path.exists():assert json.loads(path.read_text())['call_id']==claim['call_id']
    else:atomic_json(path,receipt)
    print(json.dumps(receipt,indent=2),flush=True)
