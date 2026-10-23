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
def qualify(version='engineering_v1'):
    os.environ['MUJOCO_GL']='osmesa';os.environ['PYOPENGL_PLATFORM']='osmesa'
    root=output_root(STORAGE)/'qualification'/version;root.mkdir(parents=True,exist_ok=True)
    if not (root/'started.json').exists():atomic_json(root/'started.json',dict(created_at=utc_now(),deadline=time.time()+3550))
    deadline=json.loads((root/'started.json').read_text())['deadline'];volume.commit();tick=time.monotonic()
    try:
        check=verify_source_snapshot(REMOTE,REMOTE/'experiments/rich_supervision/evidence/phase0/upstream_snapshot.json')
        atomic_json(root/'protected_source.json',check);assert check['status']=='passed'
        result=run_logged([sys.executable,'scripts/rich/qualify_square_corrections.py','--storage',str(STORAGE),'--version',version],
            root=REMOTE,output=root,name='qualification',timeout=max(1,min(3500,deadline-time.time())),commit=volume.commit)
        assert result['status']=='passed',result
        gate=json.loads((root/'gate.json').read_text());status='passed' if gate['passed'] else 'source_gate_failed';error=None
    except Exception as exc:status='failed';error=f'{type(exc).__name__}: {exc}'
    atomic_json(root/'job_status.json',dict(status=status,error=error,seconds=time.monotonic()-tick,gpu_requested=False))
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
