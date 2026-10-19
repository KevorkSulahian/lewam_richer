"""CPU preparation and a separately bounded first Q oracle pilot."""
import json
from pathlib import Path
import shutil
import sys
import modal
from modal_lewam import image as base_image, volume, STORAGE, REMOTE
from lewam.rich_supervision.provenance import atomic_json,utc_now,file_sha256
from lewam.rich_supervision.remote_runtime import run_logged,evidence_bundle,extract_evidence,validate_run_id

app=modal.App("lewam-heldout-oracle-pilot")
image=base_image.add_local_file(Path(__file__).with_name("modal_lewam.py"),"/root/modal_lewam.py")
LOCAL_ROOT=Path(__file__).parent if Path(__file__).with_name("pyproject.toml").exists() else REMOTE


@app.function(image=image,env={"MUJOCO_GL":"osmesa","PYOPENGL_PLATFORM":"osmesa"},cpu=(4,4),memory=(16384,16384),volumes={str(STORAGE):volume},
              timeout=3600,startup_timeout=600,retries=0,max_containers=1,scaledown_window=2,single_use_containers=True)
def prepare(run_id:str):
    validate_run_id(run_id)
    output=STORAGE/"results/rich_supervision/modal"/run_id/"q_prepare"
    output.mkdir(parents=True,exist_ok=True)
    with (output/"started.json").open("x") as f:json.dump({"created_at":utc_now(),"stage":"Q_prepare","gpu":False},f)
    volume.commit()
    command=[sys.executable,"scripts/rich/prepare_q.py","--storage",str(STORAGE),"--run-id",run_id]
    receipt=run_logged(command,root=REMOTE,output=output,name="prepare",timeout=3300,commit=volume.commit)
    summary={"status":receipt["status"],"command":receipt}
    atomic_json(output/"summary.json",summary);volume.commit()
    return {"summary":summary,"bundle":evidence_bundle(output)}


@app.function(image=image.add_local_dir(LOCAL_ROOT/"tests/rich_supervision","/root/lewam/tests/rich_supervision"),
              cpu=(4,4),memory=(16384,16384),volumes={str(STORAGE):volume},timeout=600,retries=0,
              max_containers=1,scaledown_window=2,single_use_containers=True)
def validate(run_id:str):
    validate_run_id(run_id)
    output=STORAGE/"results/rich_supervision/modal"/run_id/"q_validation"
    output.mkdir(parents=True,exist_ok=False)
    result=run_logged([sys.executable,"-m","pytest","tests/rich_supervision/test_q_splits.py",
        "tests/rich_supervision/test_q_runtime.py","-q","--junitxml="+str(output/"tests.xml")],
        root=REMOTE,output=output,name="q_tests",timeout=480,commit=volume.commit)
    atomic_json(output/"summary.json",result);volume.commit()
    return {"summary":result,"bundle":evidence_bundle(output)}


@app.local_entrypoint()
def main(run_id:str="q-prepare-20261019-v1",stage:str="prepare"):
    if stage not in {"prepare","validate"}:raise ValueError("Choose prepare or validate")
    target=Path("experiments/rich_supervision/evidence/modal")/run_id
    target.mkdir(parents=True,exist_ok=False)
    shutil.copyfile(Path(__file__),target/"executed_launcher.py")
    sources={}
    for path in [*sorted((LOCAL_ROOT/"scripts/rich").glob("*.py")),*sorted((LOCAL_ROOT/"lewam/rich_supervision").glob("*.py"))]:
        relative=path.relative_to(LOCAL_ROOT)
        copied=target/"source"/relative;copied.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(path,copied)
        sources[str(relative)]=file_sha256(path)
    atomic_json(target/"source_manifest.json",sources)
    call=(prepare if stage=="prepare" else validate).spawn(run_id)
    atomic_json(target/"call.json",{"created_at":utc_now(),"call_id":call.object_id,"app_id":app.app_id,"gpu":False,"run_id":run_id})
    print(json.dumps({"call_id":call.object_id,"app_id":app.app_id,"gpu":False,"run_id":run_id}),flush=True)
    result=call.get(timeout=4200)
    extract_evidence(result["bundle"],target/("q_prepare" if stage=="prepare" else "q_validation"))
    print(json.dumps(result["summary"],indent=2))
    if result["summary"]["status"]!="passed":raise RuntimeError("Q preparation failed; inspect saved evidence")
