"""Bounded TRAIN-only correction source; source gate precedes all learning."""
from pathlib import Path
import json,os,subprocess,sys,time
os.environ['LEWAM_RUNTIME_MINIMAL']='1'
from modal_lewam import ROOT,REMOTE,STORAGE,image,volume
import modal
from lewam.rich_supervision.square_corrections import RUN_ID,output_root
from lewam.rich_supervision.provenance import atomic_json,utc_now,verify_source_snapshot,file_sha256
from lewam.rich_supervision.remote_runtime import run_logged
app=modal.App('lewam-square-corrections')
contract=ROOT/'experiments/rich_supervision/SQUARE_CORRECTIONS_RUN.md'
image=image.add_local_file(ROOT/'modal_lewam.py','/root/modal_lewam.py').add_local_file(contract,str(REMOTE/'experiments/rich_supervision/SQUARE_CORRECTIONS_RUN.md'))

@app.function(image=image,cpu=(8,8),memory=(16384,16384),volumes={str(STORAGE):volume},timeout=3660,
    startup_timeout=600,retries=0,max_containers=1,single_use_containers=True,scaledown_window=2)
def qualify(version='engineering_v1',native_gpu=False):
    if native_gpu:
        os.environ['MUJOCO_GL']='egl';os.environ['PYOPENGL_PLATFORM']='egl'
    else:
        os.environ['MUJOCO_GL']='osmesa';os.environ['PYOPENGL_PLATFORM']='osmesa'
    root=output_root(STORAGE)/'qualification'/version;root.mkdir(parents=True,exist_ok=True)
    if not (root/'started.json').exists():atomic_json(root/'started.json',dict(created_at=utc_now(),deadline=time.time()+(850 if native_gpu else 3550)))
    deadline=json.loads((root/'started.json').read_text())['deadline'];volume.commit();tick=time.monotonic()
    try:
        check=verify_source_snapshot(REMOTE,REMOTE/'experiments/rich_supervision/evidence/phase0/upstream_snapshot.json')
        atomic_json(root/'protected_source.json',check);assert check['status']=='passed'
        result=run_logged([sys.executable,'scripts/rich/qualify_square_corrections.py','--storage',str(STORAGE),'--version',version],
            root=REMOTE,output=root,name='qualification',timeout=max(1,min(3500,deadline-time.time())),commit=volume.commit)
        assert result['status']=='passed',result
        gate=json.loads((root/'gate.json').read_text());status='passed' if gate['passed'] else 'source_gate_failed';error=None
    except Exception as exc:status='failed';error=f'{type(exc).__name__}: {exc}'
    atomic_json(root/'job_status.json',dict(status=status,error=error,seconds=time.monotonic()-tick,gpu_requested=native_gpu))
    volume.commit();return dict(status=status,error=error,path=str(root))

@app.local_entrypoint()
def main(version:str='engineering_v1'):
    ev=ROOT/'experiments/rich_supervision/evidence/modal'/RUN_ID;ev.mkdir(parents=True,exist_ok=True)
    receipt=ev/f'call_{version}.json';assert not receipt.exists(),'Do not duplicate a submitted engineering version'
    call=qualify.spawn(version)
    atomic_json(receipt,dict(created_at=utc_now(),app_id=app.app_id,call_id=call.object_id,version=version,
        git_head=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip(),
        sources={str(p.relative_to(ROOT)):file_sha256(p) for p in [Path(__file__),contract,ROOT/'scripts/rich/qualify_square_corrections.py',ROOT/'lewam/rich_supervision/square_corrections.py']}))
    print(receipt.read_text(),flush=True)

# All dependent jobs are serialized by the durable cloud controller below.
@app.function(image=image,gpu='L40S',cpu=(8,8),memory=(98304,98304),volumes={str(STORAGE):volume},
    timeout=5520,startup_timeout=600,retries=0,max_containers=1,single_use_containers=True,scaledown_window=2)
def gpu_stage(label,qualification):
    return execute_stage(label,qualification)

@app.function(image=image,cpu=(8,8),memory=(16384,16384),volumes={str(STORAGE):volume},
    timeout=1860,startup_timeout=600,retries=0,max_containers=1,single_use_containers=True,scaledown_window=2)
def cpu_stage(label,qualification):
    os.environ['MUJOCO_GL']='osmesa';os.environ['PYOPENGL_PLATFORM']='osmesa'
    return execute_stage(label,qualification)

def execute_stage(label,qualification):
    root=output_root(STORAGE);owner=modal.current_function_call_id()
    out=root/'stages'/(label+'_'+owner if label=='report' else label);out.mkdir(parents=True,exist_ok=True)
    started=out/'started.json'
    if started.exists():assert json.loads(started.read_text())['owner']==owner,'Another call already owns stage'
    else:atomic_json(started,dict(owner=owner,created_at=utc_now()))
    if (out/'status.json').exists():return json.loads((out/'status.json').read_text())
    if label=='collection':script='collect_square_corrections';extra=['--qualification',qualification];limit=5400;gpu=True
    elif label=='prepare':script='prepare_square_corrections';extra=[];limit=1800;gpu=False
    elif label=='report':script='report_square_corrections';extra=['--qualification',qualification];limit=1800;gpu=False
    elif label=='parity':script='check_square_correction_parity';extra=[];limit=600;gpu=True
    elif label.startswith('fit_'):script='train_square_corrections';extra=['--arm',label[4:]];limit=5400;gpu=True
    elif label.startswith('eval_'):script='evaluate_square_corrections';extra=['--case-id',label[5:]];limit=1800;gpu=True
    else:raise ValueError('Unknown fixed stage '+label)
    tick=time.monotonic();error=None
    try:
        check=verify_source_snapshot(REMOTE,REMOTE/'experiments/rich_supervision/evidence/phase0/upstream_snapshot.json')
        atomic_json(out/'protected_source.json',check);assert check['status']=='passed'
        start_record=json.loads(started.read_text())
        if 'deadline' not in start_record:
            start_record['deadline']=time.time()+limit;atomic_json(started,start_record)
        remaining=start_record['deadline']-time.time();assert remaining>0,'Original stage wall bound reached'
        # Preserve logs/progress from any preempted attempt before run_logged opens a new stream.
        if (out/'execution.log').exists():
            import shutil
            archive=out/'interrupted_attempts'/str(time.time_ns());archive.mkdir(parents=True)
            for path in [out/'execution.log',out/'execution_command.json',root/'fits'/label[4:]/'progress.json' if label.startswith('fit_') else out/'absent_progress']:
                if path.exists():shutil.copyfile(path,archive/path.name)
        command=[sys.executable,'scripts/rich/'+script+'.py','--storage',str(STORAGE),*extra]
        result=run_logged(command,root=REMOTE,output=out,name='execution',timeout=min(limit,remaining),commit=volume.commit)
        assert result['status']=='passed',result
        if label=='report':
            import hashlib
            publication=root/'publication';manifest=json.loads((publication/'archive_manifest.json').read_text())
            volume.commit();verified=[]
            for relative,entry in manifest['files'].items():
                digest=hashlib.sha256();size=0
                for block in volume.read_file('/'+str((publication/relative).relative_to(STORAGE))):digest.update(block);size+=len(block)
                assert digest.hexdigest()==entry['sha256'] and size==entry['bytes']
                verified.append(relative)
            atomic_json(publication/'archive_readback.json',dict(status='passed',files=verified,browser_qa='pending',git_publication='pending'))
        status='passed'
    except Exception as exc:status='failed';error=f'{type(exc).__name__}: {exc}'
    seconds=time.monotonic()-tick
    record=dict(status=status,label=label,error=error,seconds=seconds,gpu_requested=gpu,
        resource_proxy_usd_not_invoice=seconds*(.00085992 if gpu else .00014032),source_script_sha256=file_sha256(REMOTE/'scripts/rich'/f'{script}.py'))
    atomic_json(out/'status.json',record);volume.commit();return record

@app.function(image=image,cpu=(1,1),memory=(2048,2048),volumes={str(STORAGE):volume},
    timeout=39600,startup_timeout=600,retries=0,max_containers=1,single_use_containers=True,scaledown_window=2)
def controller(qualification,qualification_call,queue_version):
    from lewam.rich_supervision.cloud_queue import claim_submission
    # Fixed maximum requested-function reservations; excludes startup/build/storage/egress.
    reserved=5400*.00085992+1800*.00014032+600*.00085992+2*5400*.00085992+8*1800*.00085992+1800*.00014032+39000*.00001778+2400*.00014032+1800*.00085992
    assert reserved<30
    root=output_root(STORAGE);root.mkdir(parents=True,exist_ok=True)
    ledger=modal.Dict.from_name('lewam-'+RUN_ID+'-'+__import__('hashlib').sha256((qualification+queue_version).encode()).hexdigest()[:8],create_if_missing=True);owner=modal.current_function_call_id()
    ledger.put('owner',owner,skip_if_exists=True);assert ledger.get('owner')==owner,'Another controller owns this study'
    ledger.put('deadline',time.time()+39000,skip_if_exists=True)
    status='failed';error=None;calls=ledger.get('calls',[])
    queue=root/'queues'/queue_version;queue.mkdir(parents=True,exist_ok=True)
    if not (queue/'initialized.json').exists():
        import shutil
        for name in ('failure_context.json','controller_summary.json'):
            path=root/name;target=queue/('predecessor_'+name)
            if path.exists() and not target.exists():shutil.copyfile(path,target)
        if (root/'failure_context.json').exists():(root/'failure_context.json').unlink()
        if (root/'publication').exists():shutil.copytree(root/'publication',queue/'predecessor_publication',dirs_exist_ok=True)
        atomic_json(root/'controller_summary.json',dict(status='running',owner=owner,qualification=qualification,queue_version=queue_version))
        atomic_json(queue/'initialized.json',dict(owner=owner,created_at=utc_now()));volume.commit()
    def heartbeat(phase):
        atomic_json(root/'controller_heartbeat.json',dict(owner=owner,qualification=qualification,queue_version=queue_version,updated_at=utc_now(),phase=phase,calls=calls));volume.commit()
    try:
        atomic_json(queue/'budget_reservation.json',dict(requested_function_proxy_usd_not_invoice=reserved,bound=30,excludes='Startup/build/storage/egress; engineering failures recorded separately'))
        heartbeat('waiting_for_source_qualification')
        result=modal.FunctionCall.from_id(qualification_call).get(timeout=3660)
        volume.reload();assert result['status']=='passed',result
        assert json.loads((root/'qualification'/qualification/'gate.json').read_text())['passed']
        stages=['collection','prepare','parity','fit_control','fit_corrective',
            *[f'eval_{arm}_p{n}_s{seed}' for arm in ('control','corrective') for n in (10,20) for seed in (70007,170007)]]
        for label in stages:
            volume.reload();path=root/'stages'/label/'status.json'
            if label.startswith('eval_'):
                left=json.loads((root/'fits/control/summary.json').read_text());right=json.loads((root/'fits/corrective/summary.json').read_text())
                assert left['order_hashes']==right['order_hashes'] and left['updates']==right['updates']==7160
                assert left['initial_state_sha256']==right['initial_state_sha256'] and left['config_sha256']==right['config_sha256']
            if path.exists():
                assert json.loads(path.read_text())['status']=='passed','Failed stage cannot be silently resubmitted';continue
            limit=1920 if label=='prepare' or label.startswith('eval_') else 720 if label=='parity' else 5520
            assert time.time()+limit<ledger.get('deadline'),'Cloud wall bound reached'
            function=cpu_stage if label=='prepare' else gpu_stage
            key='stage:'+label
            if ledger.get(key) is None:assert not (root/'stages'/label/'started.json').exists(),'Unknown prior stage'
            claim=claim_submission(ledger,key,lambda:function.spawn(label,qualification),time.time,limit)
            if not any(r['label']==label for r in calls):calls.append(dict(label=label,call_id=claim['call_id']));ledger.put('calls',calls)
            heartbeat(label);call=modal.FunctionCall.from_id(claim['call_id'])
            try:result=call.get(timeout=max(1,min(limit,claim['deadline']-time.time())))
            except Exception:call.cancel(terminate_containers=True);raise
            volume.reload();assert result['status']=='passed',result
        a=json.loads((root/'fits/control/summary.json').read_text());b=json.loads((root/'fits/corrective/summary.json').read_text())
        assert a['order_hashes']==b['order_hashes'] and a['updates']==b['updates'] and a['initial_state_sha256']==b['initial_state_sha256']
        claim=claim_submission(ledger,'cpu:report',lambda:cpu_stage.spawn('report',qualification),time.time,1920)
        heartbeat('cpu_visual_report_and_readback')
        report=modal.FunctionCall.from_id(claim['call_id']).get(timeout=max(1,min(1920,claim['deadline']-time.time())))
        volume.reload();assert report['status']=='passed',report
        status='ml_complete_visual_report_archived_publication_pending'
    except Exception as exc:
        error=f'{type(exc).__name__}: {exc}'
        atomic_json(root/'failure_context.json',dict(error=error,owner=owner,queue_version=queue_version,calls=calls))
        volume.commit()
        try:
            if (root/'qualification'/qualification/'records.json').exists():
                claim=claim_submission(ledger,'cpu:failure_report',lambda:cpu_stage.spawn('report',qualification),time.time,1920)
                report=modal.FunctionCall.from_id(claim['call_id']).get(timeout=max(1,min(1920,claim['deadline']-time.time())))
                volume.reload();atomic_json(queue/'failure_report_status.json',report)
        except Exception as report_error:atomic_json(queue/'failure_report_error.json',dict(error=str(report_error)))
    summary=dict(status=status,error=error,completed_at=utc_now(),owner=owner,calls=calls,
        no_extra_ml_queued=True,test_access=False,publication='pending verified visual report and Git push',queue_version=queue_version,qualification=qualification)
    atomic_json(queue/'controller_summary.json',summary);atomic_json(root/'controller_summary.json',summary)
    volume.commit();return dict(status=status,error=error)

@app.local_entrypoint()
def run_all(qualification:str='engineering-v5-reachable-placement',queue_version:str='pipeline-v5'):
    ev=ROOT/'experiments/rich_supervision/evidence/modal'/RUN_ID
    receipt=ev/f'call_controller_{qualification}_{queue_version}.json';assert not receipt.exists(),'Never duplicate an owned cloud queue'
    previous=json.loads((ev/f'call_{qualification}.json').read_text())
    call=controller.spawn(qualification,previous['call_id'],queue_version)
    atomic_json(receipt,dict(created_at=utc_now(),app_id=app.app_id,call_id=call.object_id,qualification=qualification,queue_version=queue_version,
        qualification_call=previous['call_id'],git_head=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip()))
    print(receipt.read_text(),flush=True)

@app.function(image=image,cpu=(2,2),memory=(8192,8192),volumes={str(STORAGE):volume},timeout=300,
    retries=0,max_containers=1,single_use_containers=True,scaledown_window=2)
def contracts():
    root=output_root(STORAGE)/'contracts';root.mkdir(parents=True,exist_ok=True)
    result=run_logged([sys.executable,'scripts/rich/check_square_correction_contracts.py','--storage',str(STORAGE)],
        root=REMOTE,output=root,name='check',timeout=240,commit=volume.commit)
    volume.commit();return result

@app.local_entrypoint()
def check_contracts():
    print(contracts.remote(),flush=True)


@app.function(image=image,gpu='L40S',cpu=(8,8),memory=(16384,16384),volumes={str(STORAGE):volume},timeout=960,
    startup_timeout=600,retries=0,max_containers=1,single_use_containers=True,scaledown_window=2)
def qualify_native(version):
    return qualify.local(version,native_gpu=True)

@app.local_entrypoint()
def qualify_gpu(version:str='engineering-v5-reachable-placement'):
    ev=ROOT/'experiments/rich_supervision/evidence/modal'/RUN_ID;receipt=ev/f'call_{version}.json'
    assert not receipt.exists(),'Do not duplicate source qualification'
    call=qualify_native.spawn(version)
    atomic_json(receipt,dict(created_at=utc_now(),app_id=app.app_id,call_id=call.object_id,version=version,gpu_requested=True,
        git_head=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip(),
        sources={str(p.relative_to(ROOT)):file_sha256(p) for p in [Path(__file__),contract,ROOT/'scripts/rich/qualify_square_corrections.py',ROOT/'lewam/rich_supervision/square_corrections.py']}))
    print(receipt.read_text(),flush=True)

@app.function(image=image,cpu=(8,8),memory=(16384,16384),volumes={str(STORAGE):volume},timeout=1860,
    retries=0,max_containers=1,single_use_containers=True,scaledown_window=2)
def rebuild_reports_only():
    import shutil
    root=output_root(STORAGE);repair=root/'report_repair';repair.mkdir(parents=True,exist_ok=True)
    labels=['collection','prepare','parity','fit_control','fit_corrective',*[f'eval_{arm}_p{n}_s{s}' for arm in ('control','corrective') for n in (10,20) for s in (70007,170007)]]
    checks={label:json.loads((root/'stages'/label/'status.json').read_text())['status'] for label in labels}
    assert all(status=='passed' for status in checks.values()),checks
    previous=json.loads((root/'controller_summary.json').read_text());assert previous['owner']=='fc-01M5MP4R97W1BJ519Q0DWG6TNP'
    for name in ('controller_summary.json','failure_context.json'):
        if (root/name).exists():shutil.copyfile(root/name,repair/('preserved_'+name))
    if (root/'failure_context.json').exists():(root/'failure_context.json').unlink()
    volume.commit();result=execute_stage('report','engineering-v5-reachable-placement')
    assert result['status']=='passed',result
    atomic_json(root/'report_repair_summary.json',dict(status='passed',original_controller=previous['owner'],all_ml_stages_verified=True,
        stage_statuses=checks,repair='Use recorder shape/dtype-aware state digest',new_training_updates=0,new_rollouts=0,policy_inference_calls=0,
        report_script_sha256=file_sha256(REMOTE/'scripts/rich/report_square_corrections.py')))
    volume.commit();return dict(status='passed',no_ml_submitted=True)

@app.local_entrypoint()
def repair_reports():
    ev=ROOT/'experiments/rich_supervision/evidence/modal'/RUN_ID;receipt=ev/'call_report_repair.json';assert not receipt.exists()
    call=rebuild_reports_only.spawn();atomic_json(receipt,dict(app_id=app.app_id,call_id=call.object_id,created_at=utc_now(),cpu_only=True,new_rollouts=0));print(receipt.read_text(),flush=True)
