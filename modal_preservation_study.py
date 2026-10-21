"""Bounded preservation/data-expansion study on the dedicated LeWAM Volume."""
from pathlib import Path
import json
import os
import shutil
import subprocess
import sys
import time
import modal
os.environ['LEWAM_RUNTIME_MINIMAL']='1'
from modal_lewam import image as base_image,volume,STORAGE,REMOTE
from lewam.rich_supervision.preservation_study import RUN_ID,pipeline_stages,reserved_resource_proxy
from lewam.rich_supervision.provenance import atomic_json,file_sha256,utc_now,verify_source_snapshot
from lewam.rich_supervision.remote_runtime import run_logged
ROOT=Path(__file__).resolve().parent
if not (ROOT/'pyproject.toml').exists():ROOT=REMOTE
app=modal.App('lewam-preservation-expansion')
image=(base_image.add_local_file(ROOT/'modal_lewam.py','/root/modal_lewam.py')
    .add_local_dir(ROOT/'tests/rich_supervision',str(REMOTE/'tests/rich_supervision')))


@app.function(image=image,gpu='L40S',cpu=(8,8),memory=(98304,98304),volumes={str(STORAGE):volume},
    timeout=1200,startup_timeout=600,retries=0,max_containers=1,single_use_containers=True,scaledown_window=2)
def audit(resume:bool=False):
    os.environ['CUBLAS_WORKSPACE_CONFIG']=':4096:8';tick=time.monotonic()
    root=STORAGE/'results/rich_supervision/modal'/RUN_ID;root.mkdir(parents=True,exist_ok=True)
    with (root/('started_audit_resume.json' if resume else 'started_audit.json')).open('x') as f:json.dump(dict(created_at=utc_now(),container_id=os.environ.get('MODAL_TASK_ID')),f)
    volume.commit()
    try:
        protected=verify_source_snapshot(REMOTE,REMOTE/'experiments/rich_supervision/evidence/phase0/upstream_snapshot.json')
        atomic_json(root/('protected_audit_resume.json' if resume else 'protected_audit.json'),protected);assert protected['status']=='passed'
        tests=run_logged([sys.executable,'-m','pytest','tests/rich_supervision/test_preservation_study.py',
            'tests/rich_supervision/test_recovery_location.py','tests/rich_supervision/test_recovery_location_torch.py',
            'tests/rich_supervision/test_recovery_fitting_torch.py','tests/rich_supervision/test_staged.py','-q',f'--junitxml={root}/tests_audit_resume.xml' if resume else f'--junitxml={root}/tests.xml'],
            root=REMOTE,output=root,name='tests_audit_resume' if resume else 'tests',timeout=60,commit=volume.commit)
        assert tests['status']=='passed'
        result=run_logged([sys.executable,'scripts/rich/audit_preservation.py','--storage',str(STORAGE),'--output',str(root/'audit'),*(['--resume'] if resume else [])],
            root=REMOTE,output=root,name='audit_resume' if resume else 'audit',timeout=1080,commit=volume.commit);assert result['status']=='passed'
        summary=json.loads((root/'audit/summary.json').read_text())
    except Exception as exc:summary=dict(status='failed',error=f'{type(exc).__name__}: {exc}')
    atomic_json(root/('summary_audit_resume.json' if resume else 'summary_audit.json'),summary);seconds=time.monotonic()-tick
    atomic_json(root/('compute_audit_resume.json' if resume else 'compute_audit.json'),dict(seconds=seconds,resource_proxy_usd_not_invoice=seconds*.00085992,exclusions='Build/startup/storage/egress'))
    volume.commit();return summary


@app.function(image=image,gpu='L40S',cpu=(8,8),memory=(98304,98304),volumes={str(STORAGE):volume},
    timeout=2400,startup_timeout=600,retries=0,max_containers=1,single_use_containers=True,scaledown_window=2)
def gpu_stage(label):
    return execute_stage(label,cpu_only=False)


@app.function(image=image,cpu=(4,4),memory=(8192,8192),volumes={str(STORAGE):volume},
    timeout=600,retries=0,max_containers=1,single_use_containers=True,scaledown_window=2)
def cpu_stage(label):
    return execute_stage(label,cpu_only=True)


def execute_stage(label,cpu_only):
    os.environ['CUBLAS_WORKSPACE_CONFIG']=':4096:8';spec=next(r for r in pipeline_stages() if r['label']==label)
    assert cpu_only==(spec['kind'] in ('weights','sources'))
    tick=time.monotonic();root=STORAGE/'results/rich_supervision/modal'/RUN_ID
    with (root/f'started_{label}.json').open('x') as f:json.dump(dict(created_at=utc_now(),container_id=os.environ.get('MODAL_TASK_ID')),f)
    volume.commit()
    try:
        protected=verify_source_snapshot(REMOTE,REMOTE/'experiments/rich_supervision/evidence/phase0/upstream_snapshot.json')
        atomic_json(root/f'protected_{label}.json',protected);assert protected['status']=='passed'
        kind=spec['kind'];base=[sys.executable]
        if label=='preserve_recovery_s7':
            tests=run_logged([sys.executable,'-m','pytest','tests/rich_supervision/test_preservation_study.py','tests/rich_supervision/test_recovery_location.py',
                'tests/rich_supervision/test_recovery_location_torch.py','tests/rich_supervision/test_recovery_fitting_torch.py','tests/rich_supervision/test_staged.py',
                '-q',f'--junitxml={root}/study_tests.xml'],root=REMOTE,output=root,name='study_tests',timeout=60,commit=volume.commit)
            assert tests['status']=='passed'
        if kind=='fit':
            command=base+['scripts/rich/train_preservation.py','--storage',str(STORAGE),'--regime',spec['regime'],'--arm',spec['arm'],'--seed',str(spec['seed'])]
            endpoint=root/'fits'/label/'summary.json'
        elif kind=='evaluation':
            command=base+['scripts/rich/evaluate_preservation.py','--snapshot',spec['fit_label'],'--flow-seed',str(spec['flow_seed']),'--output',str(root/'evaluations'/label)]
            endpoint=root/'evaluations'/label/'outcome.json'
        elif kind=='collection':
            command=base+['scripts/rich/collect_preservation.py','--storage',str(STORAGE),'--output',str(root/'sources'/f"shard{spec['shard']}"),
                '--plan',str(root/'audit/collection_plan.json'),'--shard',str(spec['shard'])]
            endpoint=root/'sources'/f"shard{spec['shard']}"/'summary.json'
        elif kind=='preparation':
            command=base+['scripts/rich/prepare_preservation.py','--storage',str(STORAGE)];endpoint=root/'prepared/summary.json'
        else:
            command=base+['scripts/rich/verify_preservation.py','--storage',str(STORAGE),'--stage','sources' if kind=='sources' else 'weights']
            if kind=='weights':command+=['--regime',spec['regime'],'--seed',str(spec['seed'])]
            endpoint=root/('source_verification.json' if kind=='sources' else f"verification_{spec['regime']}_s{spec['seed']}.json")
        result=run_logged(command,root=REMOTE,output=root,name=label,timeout=spec['limit_seconds'],commit=volume.commit)
        assert result['status']=='passed';summary=json.loads(endpoint.read_text())
        # A shard can have no qualifying trace; global verified coverage owns the gate.
        if kind=='collection' and summary['status']=='generator_gate_failed':summary=dict(summary,stage_execution_status='passed')
    except Exception as exc:summary=dict(status='failed',error=f'{type(exc).__name__}: {exc}')
    seconds=time.monotonic()-tick;rate=(4*.0000131+8*.00000222) if cpu_only else .00085992
    atomic_json(root/f'summary_{label}.json',summary);atomic_json(root/f'compute_{label}.json',dict(seconds=seconds,resource_proxy_usd_not_invoice=seconds*rate,exclusions='Build/startup/storage/egress'))
    volume.commit();return dict(status=summary.get('stage_execution_status',summary['status']),successes=summary.get('successes'),error=summary.get('error'))


@app.function(image=image,cpu=(1,1),memory=(2048,2048),volumes={str(STORAGE):volume},
    timeout=43200,retries=0,max_containers=1,single_use_containers=True,scaledown_window=2)
def controller():
    tick=time.monotonic();deadline=tick+42600;root=STORAGE/'results/rich_supervision/modal'/RUN_ID
    with (root/'started_controller.json').open('x') as f:json.dump(dict(created_at=utc_now(),reservation=reserved_resource_proxy()),f)
    audit_summary=json.loads((root/'audit/summary.json').read_text());assert audit_summary['status']=='passed'
    assert file_sha256(root/'audit/collection_plan.json')==audit_summary['collection_plan_sha256']
    assert file_sha256(root/'audit/records.json')==audit_summary['records_sha256']
    volume.commit();calls=[];status='running';registry=dict(run_id=RUN_ID,candidates={})
    for spec in pipeline_stages():
        label=spec['label'];remaining=deadline-time.monotonic()
        if remaining<spec['limit_seconds']+120:status='controller_time_bound';break
        spent=sum(json.loads(p.read_text())['resource_proxy_usd_not_invoice'] for p in root.glob('compute_*.json'))
        if spent>39:status='resource_proxy_bound';break
        call=(cpu_stage if spec['kind'] in ('weights','sources') else gpu_stage).spawn(label)
        calls.append(dict(stage=label,created_at=utc_now(),call_id=call.object_id));atomic_json(root/'controller_calls.json',calls);volume.commit()
        try:result=call.get(timeout=min(spec['limit_seconds']+150,remaining))
        except Exception as exc:
            call.cancel(terminate_containers=True);status='failed';calls[-1]['error']=f'{type(exc).__name__}: {exc}';break
        volume.reload();calls[-1]['status']=result['status'];print(json.dumps(dict(stage=label,**result)),flush=True)
        if result['status']!='passed':status=result['status'];break
        if spec['kind']=='fit':
            registry['candidates'][label]=json.loads((root/'fits'/label/'summary.json').read_text());atomic_json(root/'checkpoints.json',registry);volume.commit()
    else:status='passed'
    seconds=time.monotonic()-tick;atomic_json(root/'controller_calls.json',calls);atomic_json(root/'controller_summary.json',dict(status=status,calls=calls,seconds=seconds))
    atomic_json(root/'compute_controller.json',dict(seconds=seconds,resource_proxy_usd_not_invoice=seconds*(.0000131+2*.00000222),exclusions='Build/startup/storage/egress'))
    volume.commit();return dict(status=status)


@app.local_entrypoint()
def main(phase:str='audit'):
    if phase not in ('audit','audit_resume','study'):raise ValueError('Only executable audit milestone is available')
    ev=ROOT/'experiments/rich_supervision/evidence/modal'/RUN_ID;snapshot=ev/f'{phase}_source';snapshot.mkdir(parents=True,exist_ok=False)
    paths=[Path(__file__),ROOT/'modal_lewam.py',ROOT/'experiments/rich_supervision/PRESERVATION_EXPANSION_RUN.md',
        *sorted((ROOT/'scripts/rich').glob('*.*')),*sorted((ROOT/'lewam/rich_supervision').glob('*.py')),
        *sorted((ROOT/'tests/rich_supervision').glob('*.py'))]
    hashes={}
    for path in paths:
        target=snapshot/'source'/path.relative_to(ROOT);target.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(path,target);hashes[str(path.relative_to(ROOT))]=file_sha256(path)
    atomic_json(snapshot/'source_manifest.json',dict(files=hashes,git_head=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip()))
    call=controller.spawn() if phase=='study' else audit.spawn(resume=phase=='audit_resume');atomic_json(ev/f'call_{phase}.json',dict(created_at=utc_now(),app_id=app.app_id,call_id=call.object_id))
    print(json.dumps(dict(status='submitted',phase=phase,app_id=app.app_id,call_id=call.object_id)),flush=True)
