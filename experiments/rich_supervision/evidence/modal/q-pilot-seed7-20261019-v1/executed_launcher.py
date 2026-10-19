"""CPU preparation and a separately bounded first Q oracle pilot."""
import json
from pathlib import Path
import shutil
import sys
import modal
from modal_lewam import image as base_image, volume, STORAGE, REMOTE
from lewam.rich_supervision.provenance import atomic_json,utc_now,file_sha256,verify_source_snapshot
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
def validate(run_id:str,q_run_id:str="q-prepare-20261019-v4"):
    validate_run_id(run_id)
    output=STORAGE/"results/rich_supervision/modal"/run_id/"q_validation"
    output.mkdir(parents=True,exist_ok=False)
    result=run_logged([sys.executable,"-m","pytest","tests/rich_supervision/test_q_splits.py",
        "tests/rich_supervision/test_q_runtime.py","-q","--junitxml="+str(output/"tests.xml")],
        root=REMOTE,output=output,name="q_tests",timeout=480,commit=volume.commit)
    if result["status"]=="passed":
        smoke=run_logged([sys.executable,"scripts/rich/check_q.py","--storage",str(STORAGE),
            "--q-artifacts",str(STORAGE/"q"/q_run_id),"--output",str(output)],root=REMOTE,
            output=output,name="real_data_smoke",timeout=120,commit=volume.commit)
        result={"status":smoke["status"],"tests":result,"real_data_smoke":smoke}
    atomic_json(output/"summary.json",result);volume.commit()
    return {"summary":result,"bundle":evidence_bundle(output)}


@app.function(image=image,gpu="L40S",cpu=(8,8),memory=(98304,98304),volumes={str(STORAGE):volume},
              timeout=5400,startup_timeout=600,retries=0,max_containers=1,scaledown_window=2,single_use_containers=True)
def pilot(run_id:str,q_run_id:str):
    import time
    from lewam.rich_supervision.baseline import episode_successes
    validate_run_id(run_id);validate_run_id(q_run_id)
    output=STORAGE/"results/rich_supervision/modal"/run_id/"q_pilot"
    output.mkdir(parents=True,exist_ok=True)
    with (output/"started.json").open("x") as f:json.dump({"created_at":utc_now(),"q_run_id":q_run_id,
        "arms":["A","B-oracle"],"seed":7,"epochs":5,"steps_per_epoch":256,"timeout_seconds":5400},f,indent=2)
    volume.commit()
    deadline=time.monotonic()+5100
    q=STORAGE/"q"/q_run_id
    outcomes=[]
    def execute(command,stage,name,limit):
        remaining=int(deadline-time.monotonic())
        if remaining<60:raise TimeoutError("Pilot shared time budget exhausted")
        receipt=run_logged(command,root=REMOTE,output=stage,name=name,timeout=min(limit,remaining),commit=volume.commit)
        if receipt["status"]!="passed":raise RuntimeError(f"Pilot stage failed: {name}; inspect preserved log")
        return receipt
    try:
        source=verify_source_snapshot(REMOTE,REMOTE/"experiments/rich_supervision/evidence/phase0/upstream_snapshot.json")
        atomic_json(output/"source_verification.json",source)
        atomic_json(output/"executed_source_hashes.json",{str(p.relative_to(REMOTE)):file_sha256(p)
            for p in [*sorted((REMOTE/"lewam/rich_supervision").glob("*.py")),
                      REMOTE/"scripts/rich/train_q.py",REMOTE/"scripts/rich/evaluate_q.py"]})
        if source["status"]!="passed":raise ValueError("Pinned upstream source changed")
        manifest=json.loads((q/"manifest.json").read_text())
        alignment=json.loads((STORAGE/"results/rich_supervision/modal"/q_run_id/"q_prepare/oracle_alignment.json").read_text())
        if manifest["status"]!="passed" or alignment["status"]!="passed":raise ValueError("Q/oracle gate incomplete")
        overfit=output/"overfit";overfit.mkdir()
        common=[sys.executable,"scripts/rich/train_q.py","--q-artifacts",str(q),"--storage",str(STORAGE)]
        execute(common+["--run-name",f"q_overfit_{run_id}","--arm","B-oracle","--output",str(overfit),"--overfit"],overfit,"overfit",420)
        if json.loads((overfit/"overfit.json").read_text())["status"]!="passed":raise ValueError("Overfit gate failed")
        for arm in ("A","B-oracle"):
            stage=output/arm;stage.mkdir()
            name=f"q_{arm.replace('-','_')}_seed7_{run_id}"
            atomic_json(output/"progress.json",{"status":"running","phase":"training","arm":arm,"updated_at":utc_now()})
            execute(common+["--run-name",name,"--arm",arm,"--output",str(stage)],stage,"training",1500)
            training=json.loads((stage/"outcome.json").read_text())
            if outcomes:
                prior=outcomes[0]["training"]
                if (training["initial_shared_state_sha256"]!=prior["initial_shared_state_sha256"]
                        or training["optimizer_updates"]!=prior["optimizer_updates"]):raise ValueError("Unmatched initialization or update counts")
                for a,b in zip(prior["history"],training["history"]):
                    if a["data_crop_trace_sha256"]!=b["data_crop_trace_sha256"] or a["validation_trace_sha256"]!=b["validation_trace_sha256"]:
                        raise ValueError("A/B sample or crop traces differ")
            atomic_json(output/"progress.json",{"status":"running","phase":"validation_rollouts","arm":arm,"updated_at":utc_now()})
            evaluation=execute([sys.executable,"scripts/rich/evaluate_q.py","--q-artifacts",str(q),
                "--policy",name,"--partition","validation","--output",str(stage)],stage,"validation_evaluation",1200)
            native_dir=STORAGE/"eval/lewam_policy"/name
            texts=list(native_dir.glob("*_results.txt"))
            if len(texts)!=1:raise ValueError("Native pilot results missing")
            flags=episode_successes(texts[0].read_text(),expected_count=20)
            videos={p.name:{"sha256":file_sha256(p),"bytes":p.stat().st_size} for p in native_dir.glob("*.mp4")}
            if len(videos)!=20:raise ValueError("Incomplete pilot video export")
            atomic_json(stage/"video_manifest.json",videos)
            shutil.copyfile(texts[0],stage/"native_validation_results.txt")
            checkpoint=STORAGE/"checkpoints"/name
            hashes={p.name:{"sha256":file_sha256(p),"bytes":p.stat().st_size} for p in checkpoint.glob("*.pt")}
            atomic_json(stage/"checkpoint_manifest.json",hashes)
            outcome={"status":"passed","synthetic":False,"protocol":"Q_pilot","arm":arm,"seed":7,
                "training":training,"validation_successes":sum(flags),"validation_episodes":20,
                "validation_success_rate":sum(flags)/20,"episode_successes":flags,"policy_seed":70007,
                "evaluation_manifest_sha256":file_sha256(q/"pilot_validation.json"),"evaluation_seconds":evaluation["elapsed_seconds"],
                "checkpoint_dir":str(checkpoint),"video_dir":str(native_dir),"test_evaluated":False}
            atomic_json(stage/"pilot_outcome.json",outcome);outcomes.append(outcome);volume.commit()
        summary={"status":"passed","synthetic":False,"scope":"one short seed-7 A/B-oracle diagnostic pilot",
            "label_source":"simulator_geometry_not_human_gold","q_artifacts":str(q),"matched_shared_init_and_traces":True,
            "test_evaluated":False,"outcomes":outcomes}
    except Exception as exc:
        summary={"status":"failed","error":f"{type(exc).__name__}: {exc}","outcomes":outcomes,"test_evaluated":False}
    atomic_json(output/"summary.json",summary)
    atomic_json(output/"progress.json",{"status":summary["status"],"completed_arms":len(outcomes),"updated_at":utc_now()})
    volume.commit()
    return {"summary":summary,"bundle":evidence_bundle(output)}


@app.local_entrypoint()
def main(run_id:str="q-prepare-20261019-v1",stage:str="prepare",q_run_id:str="q-prepare-20261019-v4"):
    if stage not in {"prepare","validate","pilot"}:raise ValueError("Choose prepare, validate or pilot")
    target=Path("experiments/rich_supervision/evidence/modal")/run_id
    target.mkdir(parents=True,exist_ok=False)
    shutil.copyfile(Path(__file__),target/"executed_launcher.py")
    sources={}
    for path in [*sorted((LOCAL_ROOT/"scripts/rich").glob("*.py")),*sorted((LOCAL_ROOT/"lewam/rich_supervision").glob("*.py"))]:
        relative=path.relative_to(LOCAL_ROOT)
        copied=target/"source"/relative;copied.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(path,copied)
        sources[str(relative)]=file_sha256(path)
    atomic_json(target/"source_manifest.json",sources)
    call=pilot.spawn(run_id,q_run_id) if stage=="pilot" else validate.spawn(run_id,q_run_id) if stage=="validate" else prepare.spawn(run_id)
    atomic_json(target/"call.json",{"created_at":utc_now(),"call_id":call.object_id,"app_id":app.app_id,"gpu":stage=="pilot","run_id":run_id,"stage":stage})
    print(json.dumps({"call_id":call.object_id,"app_id":app.app_id,"gpu":stage=="pilot","run_id":run_id}),flush=True)
    result=call.get(timeout=6000 if stage=="pilot" else 4200)
    extract_evidence(result["bundle"],target/{"prepare":"q_prepare","validate":"q_validation","pilot":"q_pilot"}[stage])
    print(json.dumps(result["summary"],indent=2))
    if result["summary"]["status"]!="passed":raise RuntimeError("Q preparation failed; inspect saved evidence")
