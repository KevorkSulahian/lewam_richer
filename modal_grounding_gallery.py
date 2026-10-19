"""Bounded CPU-only inference supplement; never fits or runs a simulator."""
import json
from pathlib import Path
import shutil
import sys
import modal
from modal_lewam import image as base_image,volume,STORAGE,REMOTE
from lewam.rich_supervision.provenance import atomic_json,file_sha256,utc_now
from lewam.rich_supervision.remote_runtime import run_logged,evidence_bundle,extract_evidence,validate_run_id
ROOT=Path(__file__).parent if Path(__file__).with_name("pyproject.toml").exists() else REMOTE
app=modal.App("lewam-grounding-phase-gallery")
image=base_image.add_local_file(Path(__file__).with_name("modal_lewam.py"),"/root/modal_lewam.py")


@app.function(image=image,cpu=(4,4),memory=(16384,16384),volumes={str(STORAGE):volume},
    timeout=300,retries=0,max_containers=1,single_use_containers=True,scaledown_window=2)
def render(run_id:str):
    validate_run_id(run_id)
    output=STORAGE/"results/rich_supervision/modal"/run_id/"phase_gallery";output.mkdir(parents=True,exist_ok=False)
    result=run_logged([sys.executable,"scripts/rich/preview_grounding_phases.py","--storage",str(STORAGE),
        "--output",str(output),"--run-id",run_id],root=REMOTE,output=output,name="inference",timeout=270,commit=volume.commit)
    if result["status"]!="passed":atomic_json(output/"summary.json",{"status":"failed","command":result})
    volume.commit();return {"summary":json.loads((output/"summary.json").read_text()),"bundle":evidence_bundle(output)}


@app.local_entrypoint()
def main(run_id:str="grounding-check-20261020-v1"):
    validate_run_id(run_id)
    dest=ROOT/"experiments/rich_supervision/evidence/modal"/run_id/"phase_gallery";dest.mkdir(parents=True,exist_ok=False)
    shutil.copyfile(Path(__file__),dest/"executed_launcher.py")
    script=ROOT/"scripts/rich/preview_grounding_phases.py";shutil.copyfile(script,dest/"executed_script.py")
    call=render.spawn(run_id)
    atomic_json(dest/"call.json",{"created_at":utc_now(),"app_id":app.app_id,"call_id":call.object_id,"script_sha256":file_sha256(script)})
    result=call.get(timeout=360);extract_evidence(result["bundle"],dest)
    print(json.dumps(result["summary"],indent=2))
    if result["summary"]["status"]!="passed":raise RuntimeError("Gallery inference failed")
