"""Gated development -> locked continuation replicas -> sealed confirmation.

This app is not launched until the actual user's40-case review has been imported.
All jobs have single-use durable claims; scored partial cases never auto-repeat.
"""
import json,os,subprocess,sys,time
os.environ['LEWAM_RUNTIME_MINIMAL']='1'
from modal_lewam import ROOT,REMOTE,STORAGE,image,volume
import modal
from lewam.rich_supervision.rss_study import RUN_ID,output_root
from lewam.rich_supervision.rss_fitting import *
from lewam.rich_supervision.rss_pipeline import development_jobs,confirmation_jobs
from lewam.rich_supervision.provenance import atomic_json,file_sha256,utc_now,verify_source_snapshot
from lewam.rich_supervision.remote_runtime import run_logged
from lewam.rich_supervision.cloud_queue import claim_submission
app=modal.App('lewam-rss-controlled-study')
image=image.add_local_file(ROOT/'modal_lewam.py','/root/modal_lewam.py')
image=image.add_local_file(ROOT/'experiments/rich_supervision/RSS_FITTING_RUN.md','experiments/rich_supervision/RSS_EVALUATION_RECOVERY_RUN.md',
        'scripts/rich/recover_rss_evaluation.py','scripts/rich/diagnose_rss_renderer.py','scripts/rich/freeze_rss_native_renderer.py','lewam/rich_supervision/rss_evaluation_recovery.py',str(REMOTE/'experiments/rich_supervision/RSS_FITTING_RUN.md'))


def verify(provenance):
    check=verify_source_snapshot(REMOTE,REMOTE/'experiments/rich_supervision/evidence/phase0/upstream_snapshot.json');assert check['status']=='passed'
    for name,sha in provenance['sources'].items():
        if not name.startswith('modal_'):assert file_sha256(REMOTE/name)==sha,name
    return check


def execute(label,kind,payload,provenance):
    root=output_root(STORAGE);out=root/'study-stages'/label;out.mkdir(parents=True,exist_ok=True)
    with (out/'started.json').open('x') as h:json.dump(dict(created_at=utc_now(),owner=modal.current_function_call_id(),payload=payload,provenance=provenance),h,indent=2)
    volume.commit();tick=time.monotonic();error=None
    try:
        atomic_json(out/'protected_source.json',verify(provenance))
        from lewam.rich_supervision.rss_gates import require_fitting,require_human_review
        if kind=='init_audit':require_human_review(STORAGE)
        else:require_fitting(STORAGE)
        if kind=='fit':
            args=['--arm',payload['arm'],'--seed',str(payload['seed']),'--weight',str(payload['weight']),'--passes',str(payload['passes'])]
            result=run_logged([sys.executable,'scripts/rich/train_rss.py','--storage',str(STORAGE),*args],root=REMOTE,output=out,name='fit',timeout=4140,commit=volume.commit)
            assert result['status']=='passed',result
        elif kind=='evaluate':
            from lewam.rich_supervision.rss_evaluation_recovery import require_renderer
            require_renderer(STORAGE)
            deadline=time.monotonic()+1860
            for passes in payload['passes']:
                for noise in payload['noise']:
                    case=f"{payload['partition']}_{payload['key']}_p{passes}_n{noise}";outcome=root/'evaluations'/case/'outcome.json'
                    if outcome.exists():
                        old=json.loads(outcome.read_text());assert old['status']=='passed' and old['case_id']==case
                        continue  # An already-scored case is reused, never resubmitted.
                    assert not outcome.parent.exists(),'Ambiguous scored partial case; stop for audit'
                    limit=deadline-time.monotonic();assert limit>30
                    args=['--fit-key',payload['key'],'--passes',str(passes),'--partition',payload['partition'],'--flow-seed',str(noise)]
                    result=run_logged([sys.executable,'scripts/rich/evaluate_rss.py','--storage',str(STORAGE),*args],
                        root=REMOTE,output=out,name=case,timeout=limit,commit=volume.commit)
                    assert result['status']=='passed',result
        elif kind=='eval_recovery':
            result=run_logged([sys.executable,'scripts/rich/recover_rss_evaluation.py','--storage',str(STORAGE)],root=REMOTE,output=out,name='recovery',timeout=540,commit=volume.commit)
            assert result['status']=='passed',result
        elif kind=='init_audit':
            cross=root/EVALUATION_DIR/'cross_runtime.json'
            if cross.exists():
                old=json.loads(cross.read_text());assert old['status']=='passed' and old['evaluation_manifest_sha256']==file_sha256(root/EVALUATION_DIR/'manifest.json')
            else:
                result=run_logged([sys.executable,'scripts/rich/check_rss_initializations.py','--storage',str(STORAGE)],
                    root=REMOTE,output=out,name='initialization_audit',timeout=540,commit=volume.commit);assert result['status']=='passed',result
        elif kind in ('select','lock'):
            args=['--selection-only'] if kind=='select' else []
            result=run_logged([sys.executable,'scripts/rich/lock_rss_confirmation.py','--storage',str(STORAGE),*args],
                root=REMOTE,output=out,name=kind,timeout=540,commit=volume.commit);assert result['status']=='passed',result
        elif kind=='report':
            result=run_logged([sys.executable,'scripts/rich/report_rss_results.py','--storage',str(STORAGE)],root=REMOTE,output=out,name='report',timeout=540,commit=volume.commit)
            assert result['status']=='passed',result
        else:raise ValueError('Unknown stage')
        status='passed'
    except Exception as exc:status='failed';error=f'{type(exc).__name__}: {exc}'
    receipt=dict(status=status,error=error,label=label,kind=kind,seconds=time.monotonic()-tick,completed_at=utc_now())
    atomic_json(out/'status.json',receipt);volume.commit();return receipt


@app.function(image=image,gpu='L40S',cpu=(8,8),memory=(98304,98304),volumes={str(STORAGE):volume},timeout=4200,startup_timeout=600,retries=0,max_containers=1,single_use_containers=True,scaledown_window=2)
def fit_stage(label,payload,provenance):return execute(label,'fit',payload,provenance)


@app.function(image=image,gpu='L40S',cpu=(8,8),memory=(16384,16384),volumes={str(STORAGE):volume},timeout=1920,startup_timeout=600,retries=0,max_containers=1,single_use_containers=True,scaledown_window=2)
def eval_stage(label,payload,provenance):
    os.environ['MUJOCO_GL']='egl';os.environ['PYOPENGL_PLATFORM']='egl'
    return execute(label,'evaluate',payload,provenance)


@app.function(image=image,cpu=(8,8),memory=(16384,16384),volumes={str(STORAGE):volume},timeout=600,startup_timeout=600,retries=0,max_containers=1,single_use_containers=True,scaledown_window=2)
def cpu_stage(label,kind,provenance):
    os.environ['MUJOCO_GL']='osmesa';os.environ['PYOPENGL_PLATFORM']='osmesa'
    return execute(label,kind,{},provenance)


def wait_stage(ledger,key,spawn,limit,log):
    claim=claim_submission(ledger,key,spawn,time.time,limit)
    log.append(dict(stage=key,call_id=claim['call_id']));volume.commit()
    result=modal.FunctionCall.from_id(claim['call_id']).get(timeout=max(1,claim['deadline']-time.time()))
    assert result['status']=='passed',result
    volume.reload();return result


@app.function(image=image,cpu=(1,1),memory=(2048,2048),volumes={str(STORAGE):volume},timeout=63240,startup_timeout=600,retries=0,max_containers=1,single_use_containers=True,scaledown_window=2)
def development(provenance):
    root=output_root(STORAGE);out=root/'development-controller-v1';out.mkdir(parents=True,exist_ok=True)
    ledger=modal.Dict.from_name('lewam-'+RUN_ID,create_if_missing=True);owner=modal.current_function_call_id()
    ledger.put('development_owner_v1',owner,skip_if_exists=True);assert ledger.get('development_owner_v1')==owner
    calls=[];error=None
    try:
        from lewam.rich_supervision.rss_gates import require_fitting,require_human_review
        require_human_review(STORAGE);verify(provenance)
        wait_stage(ledger,'initialization_audit',lambda:cpu_stage.spawn('initialization_audit','init_audit',provenance),1200,calls)
        require_fitting(STORAGE)
        profile=json.loads((root/ENGINEERING_DIR/'parity.json').read_text())['profile']
        assert profile['projected_ten_pass_seconds_with_50percent_margin']<4140,'Profile exceeds bounded fit reservation'
        summaries=[]
        for job in development_jobs():
            label='dev_fit_'+job['key']
            wait_stage(ledger,label,lambda:fit_stage.spawn(label,job,provenance),4800,calls)
            summaries.append(json.loads((root/'fits'/job['key']/'summary.json').read_text()))
            atomic_json(out/'calls.json',calls);volume.commit()
        assert len({r['initial_state_sha256'] for r in summaries})==1
        assert all(r['order_hashes']==summaries[0]['order_hashes'] for r in summaries)
        for key in ['frozen']+[r['key'] for r in development_jobs()]:
            payload=dict(key=key,passes=[0] if key=='frozen' else list(DURATIONS),partition='development',noise=list(DEVELOPMENT_NOISE))
            label='dev_eval_'+key
            wait_stage(ledger,label,lambda:eval_stage.spawn(label,payload,provenance),2520,calls)
            atomic_json(out/'calls.json',calls);volume.commit()
        wait_stage(ledger,'development_select',lambda:cpu_stage.spawn('development_select','select',provenance),1200,calls)
        claim=claim_submission(ledger,'confirmation-fits-controller-v1',lambda:confirmation_fits.spawn(provenance),time.time,60600)
        status='development_complete_confirmation_fits_queued';next_call=claim['call_id']
    except Exception as exc:status='failed';error=f'{type(exc).__name__}: {exc}';next_call=None
    result=dict(status=status,error=error,calls=calls,next_call_id=next_call,completed_at=utc_now())
    atomic_json(out/'summary.json',result);volume.commit();return result


@app.function(image=image,cpu=(1,1),memory=(2048,2048),volumes={str(STORAGE):volume},timeout=26400,startup_timeout=600,retries=0,max_containers=1,single_use_containers=True,scaledown_window=2)
def development_recovery(provenance):
    root=output_root(STORAGE);out=root/'development-recovery-controller-v1';out.mkdir(parents=True,exist_ok=True)
    ledger=modal.Dict.from_name('lewam-'+RUN_ID,create_if_missing=True);owner=modal.current_function_call_id()
    ledger.put('development_recovery_owner_v1',owner,skip_if_exists=True);assert ledger.get('development_recovery_owner_v1')==owner
    calls=[];error=None
    try:
        from lewam.rich_supervision.rss_gates import require_fitting
        require_fitting(STORAGE);verify(provenance)
        assert not (root/'development_selection.json').exists() and not (root/'final_lock.json').exists()
        wait_stage(ledger,'evaluation_preaction_recovery_v1',lambda:cpu_stage.spawn('evaluation_preaction_recovery_v1','eval_recovery',provenance),1200,calls)
        atomic_json(out/'calls.json',calls);volume.commit()
        # No fit submission: all eight ten-pass continuations and24 endpoints are reused.
        for key in ['frozen']+[r['key'] for r in development_jobs()]:
            payload=dict(key=key,passes=[0] if key=='frozen' else list(DURATIONS),partition='development',noise=list(DEVELOPMENT_NOISE))
            label='repair1_dev_eval_'+key
            wait_stage(ledger,label,lambda:eval_stage.spawn(label,payload,provenance),2520,calls)
            atomic_json(out/'calls.json',calls);volume.commit()
        wait_stage(ledger,'development_select',lambda:cpu_stage.spawn('development_select','select',provenance),1200,calls)
        claim=claim_submission(ledger,'confirmation-fits-controller-v1',lambda:confirmation_fits.spawn(provenance),time.time,60600)
        status='development_complete_confirmation_fits_queued';next_call=claim['call_id']
    except Exception as exc:status='failed';error=f'{type(exc).__name__}: {exc}';next_call=None
    result=dict(status=status,error=error,calls=calls,next_call_id=next_call,completed_at=utc_now(),development_fits_repeated=0)
    atomic_json(out/'summary.json',result);volume.commit();return result


@app.function(image=image,cpu=(1,1),memory=(2048,2048),volumes={str(STORAGE):volume},timeout=60000,startup_timeout=600,retries=0,max_containers=1,single_use_containers=True,scaledown_window=2)
def confirmation_fits(provenance):
    root=output_root(STORAGE);out=root/'confirmation-fits-controller-v1';out.mkdir(parents=True,exist_ok=True)
    ledger=modal.Dict.from_name('lewam-'+RUN_ID,create_if_missing=True);calls=[];error=None
    try:
        selected=json.loads((root/'development_selection.json').read_text())['selected']
        for job in confirmation_jobs(selected):
            label='confirm_fit_'+job['key']
            wait_stage(ledger,label,lambda:fit_stage.spawn(label,job,provenance),4800,calls)
            atomic_json(out/'calls.json',calls);volume.commit()
        wait_stage(ledger,'confirmation_lock',lambda:cpu_stage.spawn('confirmation_lock','lock',provenance),1200,calls)
        claim=claim_submission(ledger,'confirmation-evals-controller-v1',lambda:confirmation_evals.spawn(provenance),time.time,51000)
        status='fits_complete_confirmation_evaluations_queued';next_call=claim['call_id']
    except Exception as exc:status='failed';error=f'{type(exc).__name__}: {exc}';next_call=None
    result=dict(status=status,error=error,calls=calls,next_call_id=next_call,completed_at=utc_now())
    atomic_json(out/'summary.json',result);volume.commit();return result


@app.function(image=image,cpu=(1,1),memory=(2048,2048),volumes={str(STORAGE):volume},timeout=50400,startup_timeout=600,retries=0,max_containers=1,single_use_containers=True,scaledown_window=2)
def confirmation_evals(provenance):
    root=output_root(STORAGE);out=root/'confirmation-evals-controller-v1';out.mkdir(parents=True,exist_ok=True)
    ledger=modal.Dict.from_name('lewam-'+RUN_ID,create_if_missing=True);calls=[];error=None
    try:
        lock=json.loads((root/'final_lock.json').read_text());assert lock['status']=='locked'
        for key,record in lock['models'].items():
            payload=dict(key=key,passes=[record['passes']],partition='confirmation',noise=list(CONFIRMATION_NOISE))
            label='confirm_eval_'+key
            wait_stage(ledger,label,lambda:eval_stage.spawn(label,payload,provenance),2520,calls)
            atomic_json(out/'calls.json',calls);volume.commit()
        wait_stage(ledger,'final_report',lambda:cpu_stage.spawn('final_report','report',provenance),1200,calls)
        status='ml_complete_report_pending_local_readback'
    except Exception as exc:status='failed';error=f'{type(exc).__name__}: {exc}'
    result=dict(status=status,error=error,calls=calls,completed_at=utc_now(),new_jobs_queued=False)
    atomic_json(out/'summary.json',result);volume.commit();return result


@app.local_entrypoint()
def main(resume_evaluation:bool=False):
    ev=ROOT/'experiments/rich_supervision/evidence/modal'/RUN_ID
    human=json.loads((ev/'human_review_completion.json').read_text());assert human['status']=='complete' and human['review_count']==40
    budget=json.loads((ev/'budget.json').read_text());assert all(k in budget['entries'] for k in ('development-v1','confirmation-v1'))
    names=['modal_lewam.py','modal_rss_study.py','scripts/rich/train_rss.py','scripts/rich/evaluate_rss.py','scripts/rich/lock_rss_confirmation.py',
        'scripts/rich/report_rss_results.py','scripts/rich/check_rss_initializations.py','scripts/rich/rss_inference.html',
        'lewam/rich_supervision/rss_metrics.py','lewam/rich_supervision/rss_training.py','lewam/rich_supervision/rss_gates.py',
        'lewam/rich_supervision/rss_fitting.py','lewam/rich_supervision/rss_pipeline.py','lewam/rich_supervision/rss_design.py',
        'experiments/rich_supervision/RSS_FITTING_RUN.md','experiments/rich_supervision/RSS_EVALUATION_RECOVERY_RUN.md',
        'scripts/rich/recover_rss_evaluation.py','scripts/rich/diagnose_rss_renderer.py','scripts/rich/freeze_rss_native_renderer.py','lewam/rich_supervision/rss_evaluation_recovery.py',
        'lewam/rich_supervision/square_training.py','lewam/rich_supervision/square_runtime.py','lewam/rich_supervision/square_policy.py',
        'lewam/rich_supervision/square_corrections.py','lewam/rich_supervision/replay.py',
        'lewam/rich_supervision/datasets.py','lewam/rich_supervision/transforms.py','lewam/rich_supervision/reproducibility.py']
    head=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip()
    assert not subprocess.check_output(['git','status','--porcelain','--',*names],cwd=ROOT,text=True).strip()
    assert subprocess.check_output(['git','ls-remote','origin','refs/heads/main'],cwd=ROOT,text=True).split()[0]==head
    provenance=dict(git_head=head,sources={name:file_sha256(ROOT/name) for name in names},budget=budget)
    ledger=modal.Dict.from_name('lewam-'+RUN_ID,create_if_missing=True)
    if resume_evaluation:
        assert 'evaluation-runtime-repair-v1' in budget['entries']
        renderer=json.loads((ev/'evaluation-repair-v1/native-renderer-v1/summary.json').read_text());assert renderer['status']=='passed'
        claim=claim_submission(ledger,'development-recovery-controller-v1',lambda:development_recovery.spawn(provenance),time.time,27000)
    else:
        assert not (ev/'call_study_controller_v1.json').exists(),'Existing study: use explicit audited recovery'
        claim=claim_submission(ledger,'development-controller-v1',lambda:development.spawn(provenance),time.time,63840)
    receipt=dict(app_id=app.app_id,call_id=claim['call_id'],created_at=utc_now(),**provenance)
    path=ev/('call_study_recovery_v1.json' if resume_evaluation else 'call_study_controller_v1.json')
    if path.exists():assert json.loads(path.read_text())['call_id']==claim['call_id']
    else:atomic_json(path,receipt)
    print(json.dumps(dict(app_id=app.app_id,call_id=claim['call_id'],git_head=head)),flush=True)
