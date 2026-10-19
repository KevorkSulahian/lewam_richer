"""One bounded GPU worker for pretrained grounding learning/gradient checks."""
import json
from pathlib import Path
import shutil
import sys
import time
import modal
from modal_lewam import image as base_image,volume,STORAGE,REMOTE
from lewam.rich_supervision.provenance import atomic_json,file_sha256,utc_now
from lewam.rich_supervision.remote_runtime import run_logged,evidence_bundle,extract_evidence,validate_run_id

ROOT=Path(__file__).parent if Path(__file__).with_name("pyproject.toml").exists() else REMOTE
app=modal.App("lewam-grounding-learning-diagnostics")
image=(base_image.add_local_file(Path(__file__).with_name("modal_lewam.py"),"/root/modal_lewam.py")
    .add_local_dir(ROOT/"tests/rich_supervision","/root/lewam/tests/rich_supervision"))


@app.function(image=image,env={"CUBLAS_WORKSPACE_CONFIG":":4096:8"},gpu="L40S",cpu=(8,8),memory=(98304,98304),
    volumes={str(STORAGE):volume},timeout=2400,startup_timeout=600,retries=0,max_containers=1,
    single_use_containers=True,scaledown_window=2)
def run(run_id:str):
    validate_run_id(run_id);started=time.monotonic()
    output=STORAGE/"results/rich_supervision/modal"/run_id/"grounding_diagnostics"
    output.mkdir(parents=True,exist_ok=False)
    atomic_json(output/"started.json",{"created_at":utc_now(),"function_cap_seconds":2400,
        "retry_count":0,"robot_evaluation":False,"test_evaluation":False})
    volume.commit()
    try:
        tests=run_logged([sys.executable,"-m","pytest","tests/rich_supervision/test_gradient_diagnostics.py",
            "tests/rich_supervision/test_q_runtime.py","tests/rich_supervision/test_finetuning.py","-q",
            "--junitxml="+str(output/"tests.xml")],root=REMOTE,output=output,name="tests",timeout=180,commit=volume.commit)
        if tests["status"]!="passed":raise RuntimeError("Torch diagnostic tests failed")
        command=[sys.executable,"scripts/rich/diagnose_grounding.py","--storage",str(STORAGE),
            "--q-artifacts",str(STORAGE/"q/q-prepare-20261019-v4"),"--output",str(output),"--run-id",run_id]
        execution=run_logged(command,root=REMOTE,output=output,name="diagnostics",timeout=2100,commit=volume.commit)
        if execution["status"]!="passed":raise RuntimeError("Diagnostic script failed; preserve evidence, do not repeat valid fits")
        summary=json.loads((output/"summary.json").read_text())
    except Exception as exc:
        summary={"status":"failed","error":f"{type(exc).__name__}: {exc}","robot_success_evaluated":False,"test_evaluated":False}
        atomic_json(output/"summary.json",summary)
    atomic_json(output/"compute_estimate.json",{"kind":"measured_function_window_requested_resource_estimate_not_invoice",
        "seconds":time.monotonic()-started,"worker_usd_per_second":.000542+8*.0000131+96*.00000222,
        "estimated_usd":(time.monotonic()-started)*(.000542+8*.0000131+96*.00000222),
        "pricing_url":"https://modal.com/pricing","checked_on":"2026-10-20",
        "exclusions":"Image build, startup outside function, storage, egress, discounts, unrelated jobs. RLM ledgers untouched."})
    atomic_json(output/"persistent_artifacts.json",{str(p.relative_to(output)):{"sha256":file_sha256(p),"bytes":p.stat().st_size}
        for p in output.rglob("*") if p.is_file() and p.suffix in {".pt",".npz"}})
    volume.commit()
    return {"summary":summary,"bundle":evidence_bundle(output)}


@app.local_entrypoint()
def main(run_id:str="grounding-check-20261020-v1"):
    validate_run_id(run_id)
    dest=ROOT/"experiments/rich_supervision/evidence/modal"/run_id
    dest.mkdir(parents=True,exist_ok=False)
    shutil.copyfile(Path(__file__),dest/"executed_launcher.py")
    hashes={}
    for p in [*sorted((ROOT/"scripts/rich").glob("*.py")),*sorted((ROOT/"lewam/rich_supervision").glob("*.py"))]:
        relative=p.relative_to(ROOT);target=dest/"source"/relative
        target.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(p,target);hashes[str(relative)]=file_sha256(p)
    atomic_json(dest/"source_manifest.json",hashes)
    call=run.spawn(run_id)
    atomic_json(dest/"call.json",{"created_at":utc_now(),"app_id":app.app_id,"call_id":call.object_id,"run_id":run_id})
    print(json.dumps({"app_id":app.app_id,"call_id":call.object_id,"run_id":run_id}),flush=True)
    result=call.get(timeout=2700)
    extract_evidence(result["bundle"],dest/"grounding_diagnostics")
    print(json.dumps({k:v for k,v in result["summary"].items() if k not in {"frozen_fits","joint"}},indent=2),flush=True)
    if result["summary"]["status"]!="passed":raise RuntimeError("Diagnostics failed; inspect evidence")
