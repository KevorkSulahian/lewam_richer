"""CPU-only reconstruction of600 saved Square trajectories. No model inference."""
from pathlib import Path
import json,os,shutil,subprocess,sys,time
os.environ['LEWAM_RUNTIME_MINIMAL']='1'
from modal_lewam import ROOT,REMOTE,STORAGE,image,volume
import modal
from lewam.rich_supervision.square_failure import RUN_ID,output_root
from lewam.rich_supervision.provenance import atomic_json,file_sha256,utc_now,verify_source_snapshot
from lewam.rich_supervision.remote_runtime import run_logged
app=modal.App('lewam-square-saved-failure-audit')
manifest=ROOT/'experiments/rich_supervision/evidence/modal'/RUN_ID/'population.json'
contract=ROOT/'experiments/rich_supervision/SQUARE_FAILURE_AUDIT_RUN.md'
image=(image.add_local_file(ROOT/'modal_lewam.py','/root/modal_lewam.py')
    .add_local_file(manifest,str(REMOTE/'experiments/rich_supervision/evidence/modal'/RUN_ID/'population.json'))
    .add_local_file(contract,str(REMOTE/'experiments/rich_supervision/SQUARE_FAILURE_AUDIT_RUN.md')))

@app.function(image=image,cpu=(8,8),memory=(16384,16384),volumes={str(STORAGE):volume},
    timeout=3660,startup_timeout=600,retries=0,max_containers=1,single_use_containers=True,scaledown_window=2)
def audit():
    os.environ['MUJOCO_GL']='osmesa';os.environ['PYOPENGL_PLATFORM']='osmesa'
    root=output_root(STORAGE);root.mkdir(parents=True,exist_ok=True)
    if not (root/'started.json').exists():atomic_json(root/'started.json',dict(created_at=utc_now(),deadline=time.time()+3550,gpu_requested=False))
    deadline=json.loads((root/'started.json').read_text())['deadline'];volume.commit();tick=time.monotonic()
    try:
        checked=verify_source_snapshot(REMOTE,REMOTE/'experiments/rich_supervision/evidence/phase0/upstream_snapshot.json')
        atomic_json(root/'protected_source.json',checked);assert checked['status']=='passed'
        result=run_logged([sys.executable,'scripts/rich/audit_square_failures.py','--storage',str(STORAGE),'--manifest',
            str(REMOTE/'experiments/rich_supervision/evidence/modal'/RUN_ID/'population.json')],
            root=REMOTE,output=root,name='phase_audit',timeout=max(1,min(3500,deadline-time.time())),commit=volume.commit)
        assert result['status']=='passed',result
        assert json.loads((root/'summary.json').read_text())['status']=='passed'
        status,error='passed',None
    except Exception as exc:status,error='failed',f'{type(exc).__name__}: {exc}'
    seconds=time.monotonic()-tick
    atomic_json(root/'job_status.json',dict(status=status,error=error,seconds=seconds,
        resource_proxy_usd_not_invoice=seconds*.00014032,exclusions='Startup/build/storage/egress',
        gpu_requested=False,new_rollouts=0,policy_inference_calls=0,new_training_updates=0))
    volume.commit();return dict(status=status,error=error)

@app.local_entrypoint()
def main():
    ev=manifest.parent;snapshot=ev/'launch_source';snapshot.mkdir(parents=True,exist_ok=False)
    paths=[Path(__file__),ROOT/'scripts/rich/audit_square_failures.py',ROOT/'lewam/rich_supervision/square_failure.py',manifest,contract]
    for path in paths:
        target=snapshot/'source'/path.relative_to(ROOT);target.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(path,target)
    atomic_json(snapshot/'manifest.json',dict(git_head=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip(),
        files={str(p.relative_to(ROOT)):file_sha256(p) for p in paths}))
    call=audit.spawn();receipt=dict(created_at=utc_now(),app_id=app.app_id,call_id=call.object_id,cpu_only=True,new_rollouts=0)
    atomic_json(ev/'call_study.json',receipt);print(json.dumps(receipt),flush=True)
