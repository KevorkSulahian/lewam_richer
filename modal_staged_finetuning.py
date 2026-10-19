"""Bounded staged fine-tuning and three matched native robot evaluations."""
import json
from pathlib import Path
import shutil
import sys
import time
import modal
from modal_lewam import image as base_image,volume,STORAGE,REMOTE
from lewam.rich_supervision.provenance import atomic_json,file_sha256,utc_now
from lewam.rich_supervision.remote_runtime import run_logged,evidence_bundle,extract_evidence,validate_run_id
from lewam.rich_supervision.baseline import episode_successes
from lewam.rich_supervision.staged import ARMS

ROOT=Path(__file__).parent if Path(__file__).with_name("pyproject.toml").exists() else REMOTE
app=modal.App("lewam-staged-warm-head-comparison")
image=(base_image.add_local_file(Path(__file__).with_name("modal_lewam.py"),"/root/modal_lewam.py")
    .add_local_dir(ROOT/"tests/rich_supervision","/root/lewam/tests/rich_supervision"))


@app.function(image=image,env={"CUBLAS_WORKSPACE_CONFIG":":4096:8"},gpu="L40S",cpu=(8,8),memory=(98304,98304),
    volumes={str(STORAGE):volume},timeout=5400,startup_timeout=600,retries=0,max_containers=1,
    single_use_containers=True,scaledown_window=2)
def run(run_id:str):
    validate_run_id(run_id);started=time.monotonic();deadline=started+5100
    output=STORAGE/"results/rich_supervision/modal"/run_id/"staged_comparison";output.mkdir(parents=True,exist_ok=False)
    atomic_json(output/"started.json",{"created_at":utc_now(),"arms":list(ARMS),"function_cap_seconds":5400,
        "shared_deadline_seconds":5100,"retries":0,"rollouts_per_policy":20,"checkpoint_selection":"fixed_final_epoch_5"})
    volume.commit();evaluations=[]
    def execute(command,stage,name,limit):
        remaining=int(deadline-time.monotonic())
        if remaining<60:raise TimeoutError("Shared run deadline exhausted")
        result=run_logged(command,root=REMOTE,output=stage,name=name,timeout=min(limit,remaining),commit=volume.commit)
        if result["status"]!="passed":raise RuntimeError(f"Stage failed: {name}; preserve exact evidence")
        return result
    try:
        execute([sys.executable,"-m","pytest","tests/rich_supervision/test_staged.py",
            "tests/rich_supervision/test_gradient_diagnostics.py","tests/rich_supervision/test_q_runtime.py",
            "tests/rich_supervision/test_finetuning.py","-q","--junitxml="+str(output/"tests.xml")],output,"tests",180)
        atomic_json(output/"progress.json",{"phase":"training","updated_at":utc_now()})
        execute([sys.executable,"scripts/rich/train_staged.py","--storage",str(STORAGE),
            "--q-artifacts",str(STORAGE/"q/q-prepare-20261019-v4"),"--output",str(output),"--run-id",run_id],output,"training",2100)
        training=json.loads((output/"training_summary.json").read_text())
        if training["status"]!="passed":raise ValueError("Training gates incomplete")
        for arm in ARMS:
            stage=output/arm;policy=f"stage_{arm}_{run_id}"
            atomic_json(output/"progress.json",{"phase":"robot_evaluation","arm":arm,"updated_at":utc_now()})
            timing=execute([sys.executable,"scripts/rich/evaluate_q.py","--q-artifacts",str(STORAGE/"q/q-prepare-20261019-v4"),
                "--policy",policy,"--partition","validation","--protocol","FT_from_P","--output",str(stage)],stage,"evaluation",1400)
            native=STORAGE/"eval/lewam_policy"/policy;results=list(native.glob("*_results.txt"))
            if len(results)!=1:raise ValueError("Expected a single native result")
            flags=episode_successes(results[0].read_text(),expected_count=20)
            shutil.copyfile(results[0],stage/"native_results.txt")
            videos={p.name:{"sha256":file_sha256(p),"bytes":p.stat().st_size} for p in native.glob("*.mp4")}
            if set(videos)!={f"env_{i}.mp4" for i in range(20)}:raise ValueError("Missing native video")
            atomic_json(stage/"video_manifest.json",videos)
            outcome={"status":"passed","synthetic":False,"arm":arm,"policy":policy,"episodes":20,"successes":sum(flags),
                "episode_successes":flags,"success_rate":sum(flags)/20,"video_dir":str(native),
                "policy_seed":70007,"evaluation_seconds":timing["elapsed_seconds"],
                "checkpoint_sha256":file_sha256(STORAGE/"checkpoints"/policy/"lewam_best.pt"),
                "evaluation_manifest_sha256":file_sha256(STORAGE/"q/q-prepare-20261019-v4/pilot_validation.json"),
                "pretraining_evaluation_overlap":True,"test_evaluated":False}
            atomic_json(stage/"evaluation_outcome.json",outcome);evaluations.append(outcome);volume.commit()
            print(json.dumps({"arm":arm,"successes":sum(flags),"episodes":20}),flush=True)
        summary={"status":"passed","synthetic":False,"training":training,"evaluations":evaluations,
            "pretraining_evaluation_overlap":True,"generalization_claim":False,"test_evaluated":False,
            "unique_starts":20,"native_rollouts":60}
    except Exception as exc:
        summary={"status":"failed","error":f"{type(exc).__name__}: {exc}","evaluations":evaluations,"test_evaluated":False}
    atomic_json(output/"summary.json",summary)
    elapsed=time.monotonic()-started
    atomic_json(output/"compute_estimate.json",{"kind":"requested_function_resource_estimate_not_invoice","seconds":elapsed,
        "estimated_usd":elapsed*(.000542+8*.0000131+96*.00000222),"worker_usd_per_second":.000542+8*.0000131+96*.00000222,
        "pricing_url":"https://modal.com/pricing","checked_on":"2026-10-20",
        "exclusions":"Image build/startup outside function, storage, egress, discounts and unrelated jobs; RLM ledgers untouched."})
    atomic_json(output/"persistent_artifacts.json",{str(p.relative_to(output)):{"sha256":file_sha256(p),"bytes":p.stat().st_size}
        for p in output.rglob("*") if p.is_file() and p.suffix in {".npz",".jsonl"}})
    atomic_json(output/"progress.json",{"phase":"complete","status":summary["status"],"updated_at":utc_now()})
    volume.commit();return {"summary":summary,"bundle":evidence_bundle(output)}


@app.local_entrypoint()
def main(run_id:str="staged-dense-seed7-20261020-v1"):
    validate_run_id(run_id);dest=ROOT/"experiments/rich_supervision/evidence/modal"/run_id;dest.mkdir(parents=True,exist_ok=False)
    shutil.copyfile(Path(__file__),dest/"executed_launcher.py");hashes={}
    for p in [*sorted((ROOT/"scripts/rich").glob("*.py")),*sorted((ROOT/"lewam/rich_supervision").glob("*.py"))]:
        relative=p.relative_to(ROOT);target=dest/"source"/relative;target.parent.mkdir(parents=True,exist_ok=True)
        shutil.copyfile(p,target);hashes[str(relative)]=file_sha256(p)
    atomic_json(dest/"source_manifest.json",hashes)
    call=run.spawn(run_id)
    atomic_json(dest/"call.json",{"created_at":utc_now(),"app_id":app.app_id,"call_id":call.object_id,"run_id":run_id})
    print(json.dumps({"app_id":app.app_id,"call_id":call.object_id}),flush=True)
    result=call.get(timeout=5700);extract_evidence(result["bundle"],dest/"staged_comparison")
    print(json.dumps({k:v for k,v in result["summary"].items() if k not in {"training","evaluations"}},indent=2))
    if result["summary"]["status"]!="passed":raise RuntimeError("Comparison failed; inspect preserved evidence")
