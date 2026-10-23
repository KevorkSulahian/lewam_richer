"""Bounded validation-only checkpoint and feedback experiment."""
from pathlib import Path
import json,os,shutil,subprocess,sys,time
os.environ['LEWAM_RUNTIME_MINIMAL']='1'
from modal_lewam import image,volume,STORAGE,REMOTE,ROOT
import modal
from lewam.rich_supervision.square_score import RUN_ID,output_root,cases
from lewam.rich_supervision.provenance import atomic_json,file_sha256,utc_now,verify_source_snapshot
from lewam.rich_supervision.remote_runtime import run_logged

app=modal.App('lewam-square-score')
image=image.add_local_file(ROOT/'modal_lewam.py','/root/modal_lewam.py')
image=image.add_local_file(ROOT/'experiments/rich_supervision/SQUARE_SCORE_RUN.md',str(REMOTE/'experiments/rich_supervision/SQUARE_SCORE_RUN.md'))
image=image.add_local_dir(ROOT/'tests/rich_supervision',str(REMOTE/'tests/rich_supervision'))

@app.function(image=image,gpu='L40S',cpu=(8,8),memory=(98304,98304),volumes={str(STORAGE):volume},
              timeout=1950,startup_timeout=600,retries=0,max_containers=1,single_use_containers=True,scaledown_window=2)
def stage(label):
    root=output_root(STORAGE);root.mkdir(parents=True,exist_ok=True)
    with (root/f'started_{label}.json').open('x') as f:json.dump(dict(created_at=utc_now(),label=label),f)
    volume.commit();tick=time.monotonic()
    try:
        protected=verify_source_snapshot(REMOTE,REMOTE/'experiments/rich_supervision/evidence/phase0/upstream_snapshot.json')
        atomic_json(root/f'protected_{label}.json',protected);assert protected['status']=='passed'
        if label=='audit':script='audit_square_score.py';args=[];limit=1200
        else:
            assert label in {row['case_id'] for row in cases()}
            script='evaluate_square_score.py';args=['--case-id',label];limit=1800
        result=run_logged([sys.executable,'scripts/rich/'+script,'--storage',str(STORAGE),*args],root=REMOTE,output=root,name=label,timeout=limit,commit=volume.commit)
        assert result['status']=='passed',result
        status='passed';error=None
    except Exception as exc:status='failed';error=f'{type(exc).__name__}: {exc}'
    seconds=time.monotonic()-tick
    atomic_json(root/f'compute_{label}.json',dict(seconds=seconds,resource_proxy_usd_not_invoice=seconds*.00085992,exclusions='Startup/build/storage/egress'))
    atomic_json(root/f'stage_{label}.json',dict(status=status,error=error,seconds=seconds));volume.commit()
    return dict(status=status,error=error)

@app.function(image=image,cpu=(1,1),memory=(2048,2048),volumes={str(STORAGE):volume},timeout=36000,retries=0,max_containers=1,single_use_containers=True,scaledown_window=2)
def controller():
    root=output_root(STORAGE);root.mkdir(parents=True,exist_ok=True);tick=time.monotonic();deadline=tick+35500
    with (root/'started_controller.json').open('x') as f:json.dump(dict(created_at=utc_now(),new_training_updates=0,test_access=False),f)
    calls=[];status='running';volume.commit()
    for label,limit in [('audit',1200),*[(row['case_id'],1800) for row in cases()]]:
        spent=sum(json.loads(p.read_text())['resource_proxy_usd_not_invoice'] for p in root.glob('compute_*.json'))
        if spent+limit*.00085992>27.3 or deadline-time.monotonic()<limit+120:status='reservation_bound';break
        call=stage.spawn(label);calls.append(dict(label=label,call_id=call.object_id,created_at=utc_now()))
        atomic_json(root/'controller_calls.json',calls);volume.commit()
        try:result=call.get(timeout=limit+120)
        except Exception as exc:
            call.cancel(terminate_containers=True);calls[-1]['error']=f'{type(exc).__name__}: {exc}';status='failed';break
        volume.reload();calls[-1]['status']=result['status']
        if result['status']!='passed':status='failed';break
    else:status='passed'
    seconds=time.monotonic()-tick
    atomic_json(root/'controller_calls.json',calls)
    atomic_json(root/'controller_summary.json',dict(status=status,calls=calls,seconds=seconds,new_training_updates=0,test_access=False,no_extra_ml_queued=True))
    atomic_json(root/'compute_controller.json',dict(seconds=seconds,resource_proxy_usd_not_invoice=seconds*(.0000131+2*.00000222)))
    volume.commit();return dict(status=status)

def resume_local():
    """Continue undeclared-to-Modal stages only, under a durable local process.

    The original CPU controller was preempted, then its exclusive-start guard
    stopped its automatic restart. No completed or partial stage is retried.
    """
    from datetime import datetime,timezone
    ev=ROOT/'experiments/rich_supervision/evidence/modal'/RUN_ID
    artifact=ROOT.parent/'artifacts/square_score'
    original=json.loads((ev/'call_study.json').read_text())
    failed=modal.FunctionCall.from_id(original['call_id'])
    try:failed.get(timeout=1)
    except FileExistsError:pass
    else:raise RuntimeError('Original controller did not fail at its exclusive-start guard')
    assert (ev/'controller_preemption.json').is_file()
    assert json.loads((ev/'controller_preemption.json').read_text())['cause']=='Modal container preemption'
    calls=json.loads(b''.join(volume.read_file(f'/results/rich_supervision/modal/{RUN_ID}/controller_calls.json')))
    prefix=f'/results/rich_supervision/modal/{RUN_ID}'
    def read_remote(name):return json.loads(b''.join(volume.read_file(prefix+'/'+name)))
    def exists_remote(name):
        try:read_remote(name);return True
        except FileNotFoundError:return False
    def write_remote(name,value):
        local=artifact/'supervisor_receipts'/name;atomic_json(local,value)
        with volume.batch_upload(force=True) as batch:batch.put_file(local,prefix+'/'+name)
    assert not exists_remote('controller_summary.json')
    stages=[('audit',1200),*[(row['case_id'],1800) for row in cases()]]
    assert [r['label'] for r in calls]==[label for label,_ in stages[:len(calls)]]
    for row in calls:
        assert read_remote('stage_'+row['label']+'.json')['status']=='passed', 'Never retry failed or incomplete scored stages'
        assert modal.FunctionCall.from_id(row['call_id']).get(timeout=1)['status']=='passed'
        row['status']='passed'
    assert calls[0]['label']=='audit' and read_remote('checkpoint_verification.json')['status']=='passed'
    source=ev/'resume_source/source';source.mkdir(parents=True,exist_ok=False)
    paths=[Path(__file__),ROOT/'scripts/rich/evaluate_square_score.py',ROOT/'scripts/rich/audit_square_score.py',
        ROOT/'lewam/rich_supervision/square_score.py',ROOT/'lewam/rich_supervision/square_score_policy.py',
        ROOT/'experiments/rich_supervision/SQUARE_SCORE_RUN.md']
    for path in paths:
        target=source/path.relative_to(ROOT);target.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(path,target)
    atomic_json(ev/'resume_source/manifest.json',dict(git_head=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip(),
        files={str(p.relative_to(ROOT)):file_sha256(p) for p in paths},scope='Bookkeeping-only continuation; same fixed native stages and contract'))
    # The evaluator, registry, adapter and run contract must remain byte-identical.
    launch=json.loads((ev/'launch_source/source_manifest.json').read_text())['files']
    for path in paths[1:]:assert file_sha256(path)==launch[str(path.relative_to(ROOT))]
    receipt=dict(created_at=utc_now(),app_id=app.app_id,local_supervisor_pid=os.getpid(),
        completed_stages_retained=[r['label'] for r in calls],remaining_stages=[label for label,_ in stages[len(calls):]],
        no_scored_retries=True,original_app_id=original['app_id'])
    atomic_json(ev/'call_resume.json',receipt);write_remote('controller_resume.json',receipt)
    deadline=datetime.fromisoformat(original['created_at']).timestamp()+35500
    tick=time.monotonic();status='running';error=None
    write_remote('controller_calls.json',calls)
    for label,limit in stages[len(calls):]:
        assert not exists_remote('started_'+label+'.json'), 'A submitted stage must never be resubmitted'
        entries=list(volume.iterdir(prefix))
        spent=sum(read_remote(Path(entry.path).name)['resource_proxy_usd_not_invoice'] for entry in entries
                  if Path(entry.path).name.startswith('compute_') and Path(entry.path).suffix=='.json')
        if spent+limit*.00085992>27.3 or deadline-time.time()<limit+120:status='reservation_bound';break
        call=stage.spawn(label);calls.append(dict(label=label,call_id=call.object_id,created_at=utc_now()))
        write_remote('controller_calls.json',calls)
        atomic_json(artifact/'supervisor_status.json',dict(status='running',active=label,call_id=call.object_id,updated_at=utc_now()))
        try:result=call.get(timeout=limit+120)
        except Exception as exc:
            call.cancel(terminate_containers=True);error=f'{type(exc).__name__}: {exc}';calls[-1]['error']=error;status='failed';break
        calls[-1]['status']=result['status'];write_remote('controller_calls.json',calls)
        if result['status']!='passed':status='failed';error=result.get('error');break
    else:status='passed'
    write_remote('controller_summary.json',dict(status=status,error=error,calls=calls,seconds=time.monotonic()-tick,
        new_training_updates=0,test_access=False,no_extra_ml_queued=True,local_supervisor=True,
        preemption_preserved=True,completed_or_scored_stages_retried=0))
    atomic_json(artifact/'supervisor_status.json',dict(status=status,updated_at=utc_now(),error=error))
    print(json.dumps(dict(status=status,error=error)),flush=True)

@app.local_entrypoint()
def main(resume:bool=False):
    if resume:return resume_local()
    ev=ROOT/'experiments/rich_supervision/evidence/modal'/RUN_ID;snapshot=ev/'launch_source';snapshot.mkdir(parents=True,exist_ok=False)
    paths=[Path(__file__),ROOT/'modal_lewam.py',ROOT/'experiments/rich_supervision/SQUARE_SCORE_RUN.md',
        *sorted((ROOT/'scripts/rich').glob('*square_score*')),ROOT/'lewam/rich_supervision/square_score.py',ROOT/'lewam/rich_supervision/square_score_policy.py',
        *[ROOT/name for name in ('scripts/rich/evaluate_square.py','lewam/rich_supervision/square_training.py','lewam/rich_supervision/square_policy.py','lewam/rich_supervision/square_runtime.py','scripts/rich/square_viewer.html','scripts/rich/verify_square_viewer.mjs')]]
    files={}
    for path in paths:
        target=snapshot/'source'/path.relative_to(ROOT);target.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(path,target);files[str(path.relative_to(ROOT))]=file_sha256(path)
    atomic_json(snapshot/'source_manifest.json',dict(files=files,git_head=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip()))
    call=controller.spawn();receipt=dict(created_at=utc_now(),app_id=app.app_id,call_id=call.object_id)
    atomic_json(ev/'call_study.json',receipt);print(json.dumps(receipt),flush=True)
