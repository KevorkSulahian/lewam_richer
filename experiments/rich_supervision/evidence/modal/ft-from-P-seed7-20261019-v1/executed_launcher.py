"""Bounded paired fine-tuning of the completed P checkpoint, separate from Q."""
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

ROOT=Path(__file__).parent if Path(__file__).with_name("pyproject.toml").exists() else REMOTE
app=modal.App("lewam-paired-checkpoint-finetuning")
image=base_image.add_local_file(Path(__file__).with_name("modal_lewam.py"),"/root/modal_lewam.py")
Q_ID="q-prepare-20261019-v4"
VALIDATION_ID="ft-checks-20261019-v1"


@app.function(image=image.add_local_dir(ROOT/"tests/rich_supervision","/root/lewam/tests/rich_supervision"),
    cpu=(4,4),memory=(16384,16384),volumes={str(STORAGE):volume},timeout=600,retries=0,
    max_containers=1,single_use_containers=True,scaledown_window=2)
def validate(run_id:str):
    output=STORAGE/"results/rich_supervision/modal"/run_id/"fine_tuning_validation"
    output.mkdir(parents=True,exist_ok=False)
    tests=run_logged([sys.executable,"-m","pytest","tests/rich_supervision/test_finetuning.py",
        "tests/rich_supervision/test_q_runtime.py","tests/rich_supervision/test_q_splits.py","-q",
        "--junitxml="+str(output/"tests.xml")],root=REMOTE,output=output,name="tests",timeout=240,commit=volume.commit)
    smoke=None
    if tests["status"]=="passed":
        smoke=run_logged([sys.executable,"scripts/rich/check_q.py","--storage",str(STORAGE),
            "--q-artifacts",str(STORAGE/"q"/Q_ID),"--output",str(output),"--init-policy",SOURCE_POLICY],
            root=REMOTE,output=output,name="pretrained_smoke",timeout=240,commit=volume.commit)
    summary={"status":"passed" if smoke and smoke["status"]=="passed" else "failed","tests":tests,"smoke":smoke}
    atomic_json(output/"summary.json",summary);volume.commit()
    return {"summary":summary,"bundle":evidence_bundle(output)}


@app.function(image=image,env={"CUBLAS_WORKSPACE_CONFIG":":4096:8"},gpu="L40S",cpu=(8,8),memory=(98304,98304),
    volumes={str(STORAGE):volume},timeout=5400,startup_timeout=600,retries=0,max_containers=1,
    single_use_containers=True,scaledown_window=2)
def run(run_id:str):
    from lewam.rich_supervision.baseline import episode_successes
    validate_run_id(run_id)
    output=STORAGE/"results/rich_supervision/modal"/run_id/"fine_tuning"
    output.mkdir(parents=True,exist_ok=False)
    atomic_json(output/"started.json",{"created_at":utc_now(),"protocol":PROTOCOL,"source_policy":SOURCE_POLICY,
        "source_checkpoint_sha256":SOURCE_SHA256,"epochs_per_arm":20,"steps_per_epoch":256,
        "learning_rate":1e-5,"seed":7,"policy_seed":70007,"function_cap_seconds":5400,
        "pretraining_evaluation_overlap":True,"test_evaluated":False})
    volume.commit();deadline=time.monotonic()+5100;outcomes=[]
    q=STORAGE/"q"/Q_ID;source=STORAGE/"checkpoints"/SOURCE_POLICY
    def execute(command,stage,name,limit):
        remaining=int(deadline-time.monotonic())
        if remaining<60:raise TimeoutError("Fine-tuning shared time budget exhausted")
        result=run_logged(command,root=REMOTE,output=stage,name=name,timeout=min(limit,remaining),commit=volume.commit)
        if result["status"]!="passed":raise RuntimeError(f"Stage failed: {name}; inspect preserved evidence")
        return result
    def evaluate(policy,arm,stage,training=None):
        atomic_json(output/"progress.json",{"status":"running","phase":"evaluation","arm":arm,"updated_at":utc_now()})
        command=[sys.executable,"scripts/rich/evaluate_q.py","--q-artifacts",str(q),"--policy",policy,
            "--partition","validation","--protocol",PROTOCOL,"--output",str(stage)]
        timing=execute(command,stage,"evaluation",1200)
        native=STORAGE/"eval/lewam_policy"/policy;paths=list(native.glob("*_results.txt"))
        if len(paths)!=1:raise ValueError("Expected one native result")
        flags=episode_successes(paths[0].read_text(),expected_count=20)
        shutil.copyfile(paths[0],stage/"native_results.txt")
        videos={p.name:{"sha256":file_sha256(p),"bytes":p.stat().st_size} for p in native.glob("*.mp4")}
        if set(videos)!={f"env_{i}.mp4" for i in range(20)}:raise ValueError("Incomplete video evidence")
        atomic_json(stage/"video_manifest.json",videos)
        checkpoint=STORAGE/"checkpoints"/policy
        atomic_json(stage/"checkpoint_manifest.json",{p.name:{"sha256":file_sha256(p),"bytes":p.stat().st_size} for p in checkpoint.glob("*.pt")})
        result={"status":"passed","synthetic":False,"protocol":PROTOCOL,"arm":arm,"training":training,
            "successes":sum(flags),"episodes":20,"success_rate":sum(flags)/20,"episode_successes":flags,
            "checkpoint_sha256":file_sha256(checkpoint/"lewam_best.pt"),"checkpoint_dir":str(checkpoint),
            "video_dir":str(native),"evaluation_seconds":timing["elapsed_seconds"],"policy_seed":70007,
            "evaluation_manifest_sha256":file_sha256(q/"pilot_validation.json"),
            "pretraining_evaluation_overlap":True,"test_evaluated":False}
        atomic_json(stage/"evaluation_outcome.json",result);volume.commit();outcomes.append(result)
        return result
    try:
        verified=verify_source_snapshot(REMOTE,REMOTE/"experiments/rich_supervision/evidence/phase0/upstream_snapshot.json")
        atomic_json(output/"native_source_verification.json",verified)
        if verified["status"]!="passed":raise ValueError("Protected native source changed")
        checked=json.loads((STORAGE/"results/rich_supervision/modal"/VALIDATION_ID/"fine_tuning_validation/summary.json").read_text())
        if checked["status"]!="passed":raise ValueError("Pretrained real-data CPU gate has not passed")
        if file_sha256(source/"lewam_best.pt")!=SOURCE_SHA256:raise ValueError("Original checkpoint changed")
        if file_sha256(STORAGE/"datasets/toolhang.h5")!="98a2578938aae6175a1ab1d28ce308bee45ecda1d662f4109998dfe6e04fca0b":raise ValueError("Dataset changed")
        atomic_json(output/"executed_source_hashes.json",{str(p.relative_to(REMOTE)):file_sha256(p) for p in
            [*sorted((REMOTE/"lewam/rich_supervision").glob("*.py")),REMOTE/"scripts/rich/train_q.py",REMOTE/"scripts/rich/evaluate_q.py"]})
        split=json.loads((q/"split.json").read_text())
        ref_policy=f"ft_reference_{run_id}";ref_dir=STORAGE/"checkpoints"/ref_policy;ref_dir.mkdir()
        for name in ("lewam_best.pt","lewam_config.json"):shutil.copyfile(source/name,ref_dir/name)
        atomic_json(ref_dir/"ft_run.json",{"protocol":PROTOCOL,"split_sha256":split["sha256"],"fit_partition":"none",
            "initial_checkpoint_sha256":SOURCE_SHA256,"normalization_source":"unchanged_P_checkpoint",
            "pretraining_evaluation_overlap":True})
        stage=output/"Original";stage.mkdir();evaluate(ref_policy,"Original",stage)
        prior=None
        for arm in ("A","B-oracle"):
            stage=output/arm;stage.mkdir();policy=f"ft_{arm.replace('-','_')}_{run_id}"
            atomic_json(output/"progress.json",{"status":"running","phase":"fine_tuning","arm":arm,"updated_at":utc_now()})
            execute([sys.executable,"scripts/rich/train_q.py","--q-artifacts",str(q),"--storage",str(STORAGE),
                "--run-name",policy,"--arm",arm,"--output",str(stage),"--epochs","20","--steps","256",
                "--init-policy",SOURCE_POLICY],stage,"training",1500)
            training=json.loads((stage/"outcome.json").read_text())
            config=json.loads((stage/"run_config.json").read_text())
            if training["optimizer_updates"]!=5120 or config["initial_checkpoint_sha256"]!=SOURCE_SHA256:raise ValueError("Wrong fine-tuning budget or initialization")
            if json.loads((STORAGE/"checkpoints"/policy/"lewam_config.json").read_text())!=json.loads((source/"lewam_config.json").read_text()):raise ValueError("Policy action units changed")
            if prior:
                if training["initial_shared_state_sha256"]!=prior["initial_shared_state_sha256"]:raise ValueError("Initial states differ")
                if len(training["history"])!=len(prior["history"]):raise ValueError("Different epoch counts")
                for a,b in zip(training["history"],prior["history"]):
                    for key in ("data_crop_trace_sha256","validation_trace_sha256"):
                        if a[key]!=b[key]:raise ValueError("Sample or crop traces differ")
                initial_a=json.loads((output/"A/initial_validation.json").read_text())["action_loss"]
                initial_b=json.loads((stage/"initial_validation.json").read_text())["action_loss"]
                if abs(initial_a-initial_b)>1e-6:raise ValueError("Initial action losses differ")
            prior=training
            evaluate(policy,arm,stage,training)
        if file_sha256(source/"lewam_best.pt")!=SOURCE_SHA256:raise ValueError("Original checkpoint was mutated")
        summary={"status":"passed","synthetic":False,"protocol":PROTOCOL,"outcomes":outcomes,
            "matched_shared_init_and_traces":True,"original_checkpoint_unchanged":True,
            "pretraining_evaluation_overlap":True,"generalization_claim":False,"test_evaluated":False}
    except Exception as exc:
        summary={"status":"failed","error":f"{type(exc).__name__}: {exc}","outcomes":outcomes,"test_evaluated":False}
    atomic_json(output/"summary.json",summary)
    atomic_json(output/"progress.json",{"status":summary["status"],"completed_evaluations":len(outcomes),"updated_at":utc_now()})
    volume.commit();return {"summary":summary,"bundle":evidence_bundle(output)}


@app.local_entrypoint()
def main(run_id:str=VALIDATION_ID,stage:str="validate"):
    validate_run_id(run_id)
    if stage not in {"validate","run"}:raise ValueError("Choose validate or run")
    dest=Path("experiments/rich_supervision/evidence/modal")/run_id;dest.mkdir(parents=True,exist_ok=False)
    shutil.copyfile(Path(__file__),dest/"executed_launcher.py")
    hashes={}
    for p in [*sorted((ROOT/"scripts/rich").glob("*.py")),*sorted((ROOT/"lewam/rich_supervision").glob("*.py"))]:
        relative=p.relative_to(ROOT);copy=dest/"source"/relative;copy.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(p,copy);hashes[str(relative)]=file_sha256(p)
    atomic_json(dest/"source_manifest.json",hashes)
    call=validate.spawn(run_id) if stage=="validate" else run.spawn(run_id)
    atomic_json(dest/"call.json",{"created_at":utc_now(),"app_id":app.app_id,"call_id":call.object_id,"stage":stage,"run_id":run_id})
    print(json.dumps({"app_id":app.app_id,"call_id":call.object_id,"stage":stage}),flush=True)
    result=call.get(timeout=6000 if stage=="run" else 900)
    extract_evidence(result["bundle"],dest/("fine_tuning_validation" if stage=="validate" else "fine_tuning"))
    print(json.dumps({k:v for k,v in result["summary"].items() if k!="outcomes"},indent=2))
    if result["summary"]["status"]!="passed":raise RuntimeError("Fine-tuning stage failed; evidence preserved")
