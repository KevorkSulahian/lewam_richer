"""Evaluation-only diagnostic of the two fixed epoch-20 fine-tuned weights."""
import json
from pathlib import Path
import shutil
import sys
import time
import modal
from modal_lewam import image as base_image,volume,STORAGE,REMOTE
from lewam.rich_supervision.finetuning import SOURCE_POLICY,SOURCE_SHA256,PROTOCOL
from lewam.rich_supervision.provenance import atomic_json,file_sha256,utc_now,verify_source_snapshot
from lewam.rich_supervision.remote_runtime import run_logged,evidence_bundle,extract_evidence,validate_run_id

app=modal.App("lewam-finetuning-final-checkpoint-evaluation")
image=base_image.add_local_file(Path(__file__).with_name("modal_lewam.py"),"/root/modal_lewam.py")
ROOT=Path(__file__).parent if Path(__file__).with_name("pyproject.toml").exists() else REMOTE
PRIMARY="ft-from-P-seed7-20261019-v1"


@app.function(image=image,env={"CUBLAS_WORKSPACE_CONFIG":":4096:8"},gpu="L40S",cpu=(8,8),memory=(98304,98304),
    volumes={str(STORAGE):volume},timeout=2400,startup_timeout=600,retries=0,max_containers=1,
    single_use_containers=True,scaledown_window=2)
def evaluate(run_id:str):
    from lewam.rich_supervision.baseline import episode_successes
    validate_run_id(run_id)
    root=STORAGE/"results/rich_supervision/modal"/PRIMARY/"fine_tuning"
    prior=json.loads((root/"summary.json").read_text())
    if prior["status"]!="passed":raise ValueError("Primary comparison must complete successfully first")
    output=STORAGE/"results/rich_supervision/modal"/run_id/"final_epoch_diagnostic"
    output.mkdir(parents=True,exist_ok=False)
    atomic_json(output/"started.json",{"created_at":utc_now(),"primary_run":PRIMARY,"training":False,
        "epochs":20,"updates_in_evaluated_weights":5120,"policy_seed":70007,"timeout_seconds":2400})
    volume.commit();deadline=time.monotonic()+2280;outcomes=[]
    try:
        verified=verify_source_snapshot(REMOTE,REMOTE/"experiments/rich_supervision/evidence/phase0/upstream_snapshot.json")
        atomic_json(output/"native_source_verification.json",verified)
        if verified["status"]!="passed":raise ValueError("Native source changed")
        for original in prior["outcomes"][1:]:
            arm=original["arm"];stage=output/arm;stage.mkdir()
            source=Path(original["checkpoint_dir"])
            expected=json.loads((root/arm/"checkpoint_manifest.json").read_text())["lewam_latest.pt"]["sha256"]
            if file_sha256(source/"lewam_latest.pt")!=expected:raise ValueError("Final checkpoint changed")
            if original["training"]["epochs"]!=20 or original["training"]["optimizer_updates"]!=5120:raise ValueError("Not the fixed full-budget checkpoint")
            policy=f"ft_final_{arm.replace('-','_')}_{run_id}";dest=STORAGE/"checkpoints"/policy;dest.mkdir()
            shutil.copyfile(source/"lewam_latest.pt",dest/"lewam_best.pt")
            shutil.copyfile(source/"lewam_config.json",dest/"lewam_config.json")
            metadata=json.loads((source/"ft_run.json").read_text())
            metadata.update(evaluated_epoch=20,evaluated_updates=5120,selection_rule="fixed_final_epoch_secondary_diagnostic",source_policy=str(source))
            atomic_json(dest/"ft_run.json",metadata)
            atomic_json(output/"progress.json",{"status":"running","arm":arm,"phase":"final_epoch_evaluation","updated_at":utc_now()})
            remaining=int(deadline-time.monotonic())
            if remaining<60:raise TimeoutError("Shared diagnostic deadline reached")
            timing=run_logged([sys.executable,"scripts/rich/evaluate_q.py","--q-artifacts",str(STORAGE/"q/q-prepare-20261019-v4"),
                "--policy",policy,"--partition","validation","--protocol",PROTOCOL,"--output",str(stage)],
                root=REMOTE,output=stage,name="evaluation",timeout=min(1100,remaining),commit=volume.commit)
            if timing["status"]!="passed":raise RuntimeError(f"Final-epoch evaluation failed for {arm}")
            native=STORAGE/"eval/lewam_policy"/policy;texts=list(native.glob("*_results.txt"))
            if len(texts)!=1:raise ValueError("Expected one native result")
            flags=episode_successes(texts[0].read_text(),expected_count=20)
            shutil.copyfile(texts[0],stage/"native_results.txt")
            videos={p.name:{"sha256":file_sha256(p),"bytes":p.stat().st_size} for p in native.glob("*.mp4")}
            if set(videos)!={f"env_{i}.mp4" for i in range(20)}:raise ValueError("Incomplete native videos")
            atomic_json(stage/"video_manifest.json",videos)
            outcome={"status":"passed","synthetic":False,"protocol":PROTOCOL,"arm":arm,"epochs":20,
                "optimizer_updates":5120,"checkpoint_selection":"fixed_final_epoch_secondary_diagnostic",
                "source_checkpoint_file":"lewam_latest.pt","source_checkpoint_sha256":expected,
                "checkpoint_sha256":file_sha256(dest/"lewam_best.pt"),"checkpoint_dir":str(dest),"video_dir":str(native),
                "successes":sum(flags),"episodes":20,"success_rate":sum(flags)/20,"episode_successes":flags,
                "policy_seed":70007,"evaluation_seconds":timing["elapsed_seconds"],
                "evaluation_manifest_sha256":file_sha256(STORAGE/"q/q-prepare-20261019-v4/pilot_validation.json"),
                "pretraining_evaluation_overlap":True,"test_evaluated":False}
            if outcome["checkpoint_sha256"]!=expected:raise ValueError("Copied checkpoint bytes differ")
            atomic_json(stage/"evaluation_outcome.json",outcome);outcomes.append(outcome);volume.commit()
        if file_sha256(STORAGE/"checkpoints"/SOURCE_POLICY/"lewam_best.pt")!=SOURCE_SHA256:raise ValueError("Original source changed")
        summary={"status":"passed","synthetic":False,"protocol":PROTOCOL,"training":False,"primary_run":PRIMARY,
            "scope":"Fixed final-epoch diagnostic; original selection rule remains primary","outcomes":outcomes,
            "pretraining_evaluation_overlap":True,"test_evaluated":False}
    except Exception as exc:
        summary={"status":"failed","error":f"{type(exc).__name__}: {exc}","outcomes":outcomes,"training":False}
    atomic_json(output/"summary.json",summary)
    atomic_json(output/"progress.json",{"status":summary["status"],"completed_evaluations":len(outcomes),"updated_at":utc_now()})
    volume.commit();return {"summary":summary,"bundle":evidence_bundle(output)}


@app.local_entrypoint()
def main(run_id:str="ft-final-epoch20-20261019-v1"):
    validate_run_id(run_id)
    target=Path("experiments/rich_supervision/evidence/modal")/run_id;target.mkdir(parents=True,exist_ok=False)
    shutil.copyfile(Path(__file__),target/"executed_launcher.py")
    source=ROOT/"scripts/rich/evaluate_q.py";shutil.copyfile(source,target/"executed_evaluator.py")
    atomic_json(target/"source_manifest.json",{"scripts/rich/evaluate_q.py":file_sha256(source),
        "lewam/rich_supervision/finetuning.py":file_sha256(ROOT/"lewam/rich_supervision/finetuning.py")})
    call=evaluate.spawn(run_id)
    atomic_json(target/"call.json",{"created_at":utc_now(),"app_id":app.app_id,"call_id":call.object_id,"run_id":run_id,"training":False})
    print(json.dumps({"app_id":app.app_id,"call_id":call.object_id,"training":False}),flush=True)
    result=call.get(timeout=3000);extract_evidence(result["bundle"],target/"final_epoch_diagnostic")
    print(json.dumps({k:v for k,v in result["summary"].items() if k!="outcomes"},indent=2))
    if result["summary"]["status"]!="passed":raise RuntimeError("Final-epoch diagnostic failed; receipts preserved")
