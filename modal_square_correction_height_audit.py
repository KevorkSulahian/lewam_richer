"""CPU-only independent audit of already collected TRAIN corrections."""
import os,sys,json
os.environ['LEWAM_RUNTIME_MINIMAL']='1'
from modal_square_corrections import ROOT,REMOTE,STORAGE,image,volume
from lewam.rich_supervision.square_corrections import output_root,RUN_ID
from lewam.rich_supervision.remote_runtime import run_logged
from lewam.rich_supervision.provenance import atomic_json,utc_now,verify_source_snapshot
import modal
app=modal.App('lewam-square-correction-height-audit')
image=image.add_local_file(ROOT/'modal_square_corrections.py','/root/modal_square_corrections.py')
@app.function(image=image,cpu=(4,4),memory=(8192,8192),volumes={str(STORAGE):volume},timeout=360,retries=0,
    max_containers=1,single_use_containers=True,scaledown_window=2)
def audit():
    os.environ['MUJOCO_GL']='osmesa';os.environ['PYOPENGL_PLATFORM']='osmesa'
    out=output_root(STORAGE)/'height_audit';out.mkdir(parents=True,exist_ok=True)
    checked=verify_source_snapshot(REMOTE,REMOTE/'experiments/rich_supervision/evidence/phase0/upstream_snapshot.json');assert checked['status']=='passed'
    result=run_logged([sys.executable,'scripts/rich/audit_square_correction_heights.py','--storage',str(STORAGE)],root=REMOTE,output=out,name='audit',timeout=300,commit=volume.commit)
    volume.commit();return result
@app.local_entrypoint()
def main():
    receipt=ROOT/'experiments/rich_supervision/evidence/modal'/RUN_ID/'call_height_audit.json';assert not receipt.exists()
    call=audit.spawn();atomic_json(receipt,dict(app_id=app.app_id,call_id=call.object_id,created_at=utc_now(),cpu_only=True));print(receipt.read_text(),flush=True)
