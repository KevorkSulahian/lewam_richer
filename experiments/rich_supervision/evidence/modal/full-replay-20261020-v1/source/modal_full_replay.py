"""Two sequential native full-trajectory replay traces of the unchanged policy."""
from pathlib import Path
import json
import os
import shutil
import sys
import time
import modal
from modal_lewam import image as base_image, volume, STORAGE, REMOTE
from lewam.rich_supervision.provenance import atomic_json, file_sha256, utc_now, verify_source_snapshot
from lewam.rich_supervision.remote_runtime import run_logged, evidence_bundle, extract_evidence, validate_run_id
from lewam.rich_supervision.baseline import episode_successes

ROOT = Path(__file__).resolve().parent
if not (ROOT / "pyproject.toml").exists(): ROOT = REMOTE
app = modal.App("lewam-full-trajectory-replay")
image = (base_image.add_local_file(ROOT / "modal_lewam.py", "/root/modal_lewam.py")
         .add_local_dir(ROOT / "tests/rich_supervision", "/root/lewam/tests/rich_supervision"))


@app.function(image=image, env={"CUBLAS_WORKSPACE_CONFIG": ":4096:8"}, gpu="L40S",
    cpu=(8,8), memory=(98304,98304), volumes={str(STORAGE):volume},
    timeout=900, startup_timeout=600, retries=0, max_containers=1,
    single_use_containers=True, scaledown_window=2)
def run(run_id: str, repeat: int):
    validate_run_id(run_id)
    if repeat not in (0,1): raise ValueError("Exactly two declared repeats")
    start = time.monotonic()
    output = STORAGE / "results/rich_supervision/modal" / run_id / "full_replay"
    output.mkdir(parents=True, exist_ok=True)
    stage = output / f"repeat_{repeat}"
    if stage.exists() or (output / f"started_{repeat}.json").exists():
        raise ValueError("Refusing to repeat or overwrite a diagnostic invocation")
    atomic_json(output / f"started_{repeat}.json", {"created_at":utc_now(),"repeat":repeat,
        "function_cap_seconds":900,"child_cap_seconds":780,"container_id":os.environ.get("MODAL_TASK_ID"),
        "training":False,"test_evaluated":False,"native_full_trajectory":True})
    volume.commit()
    try:
        protected = verify_source_snapshot(REMOTE, REMOTE / "experiments/rich_supervision/evidence/phase0/upstream_snapshot.json")
        atomic_json(output / f"protected_source_{repeat}.json", protected)
        if protected["status"] != "passed": raise ValueError("Protected source differs")
        tests = run_logged([sys.executable,"-m","pytest","tests/rich_supervision/test_replay.py","-q",
            f"--junitxml={output}/tests_{repeat}.xml"],root=REMOTE,output=output,name=f"tests_{repeat}",timeout=45,commit=volume.commit)
        if tests["status"] != "passed": raise RuntimeError("Trace invariant tests failed")
        child = run_logged([sys.executable,"scripts/rich/diagnose_replay.py","--variant","native","--repeat",str(repeat),
            "--full-trajectory","--output",str(stage)],root=REMOTE,output=output,name=f"evaluation_{repeat}",timeout=780,commit=volume.commit)
        if child["status"] != "passed": raise RuntimeError("Full replay failed; no adaptive retry")
        outcome = json.loads((stage / "outcome.json").read_text())
        paths = list(Path(outcome["native_video_dir"]).glob("*_results.txt"))
        if len(paths) != 1: raise ValueError("Expected one isolated native result")
        flags = episode_successes(paths[0].read_text(), expected_count=20)
        if flags != outcome["full_result"]["episode_successes"]: raise ValueError("Native score and trace disagree")
        shutil.copyfile(paths[0],stage/"native_results.txt")
        summary = {"status":"passed","repeat":repeat,"successes":sum(flags),"episodes":20,
            "episode_successes":flags,"world_steps":outcome["world_steps"],"trace_sha256":outcome["trace_sha256"],
            "video_count":len(outcome["video_manifest"]),"native_video_dir":outcome["native_video_dir"],
            "checkpoint_sha256":outcome["checkpoint_sha256"],"hardware":outcome["hardware"],
            "container_id":os.environ.get("MODAL_TASK_ID"),"training":False,"test_evaluated":False,
            "scope":"Instrumented unchanged-policy diagnostic; all prior reference scores preserved, no checkpoint selection."}
    except Exception as exc:
        summary = {"status":"failed","repeat":repeat,"error":f"{type(exc).__name__}: {exc}","test_evaluated":False}
    atomic_json(output/f"summary_{repeat}.json",summary)
    elapsed = time.monotonic()-start
    atomic_json(output/f"compute_{repeat}.json",{"kind":"requested_function_resource_proxy_not_invoice","seconds":elapsed,
        "usd_per_second_previously_recorded":.00085992,"estimated_usd":elapsed*.00085992,
        "exclusions":"Image startup/build, storage, egress and unrelated jobs; RLM resources and ledgers untouched."})
    atomic_json(output/f"persistent_{repeat}.json",{str(p.relative_to(output)):{"sha256":file_sha256(p),"bytes":p.stat().st_size}
        for p in stage.rglob("*.npz")})
    volume.commit()
    return {"summary":summary,"bundle":evidence_bundle(output)}


@app.local_entrypoint()
def main(run_id: str = "full-replay-20261020-v1"):
    validate_run_id(run_id)
    dest = ROOT/"experiments/rich_supervision/evidence/modal"/run_id
    dest.mkdir(parents=True,exist_ok=False)
    sources = [Path(__file__),ROOT/"scripts/rich/diagnose_replay.py",ROOT/"lewam/rich_supervision/replay.py",
        ROOT/"tests/rich_supervision/test_replay.py",ROOT/"experiments/rich_supervision/FULL_REPLAY_RUN.md"]
    hashes = {}
    for path in sources:
        relative = path.relative_to(ROOT);target = dest/"source"/relative
        target.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(path,target);hashes[str(relative)]=file_sha256(path)
    atomic_json(dest/"source_manifest.json",hashes)
    results = []
    for repeat in [0,1]:
        call = run.spawn(run_id,repeat)
        atomic_json(dest/f"call_{repeat}.json",{"created_at":utc_now(),"run_id":run_id,"repeat":repeat,"app_id":app.app_id,"call_id":call.object_id})
        print(json.dumps({"repeat":repeat,"app_id":app.app_id,"call_id":call.object_id}),flush=True)
        result = call.get(timeout=1000)
        extract_evidence(result["bundle"],dest/"full_replay")
        print(json.dumps(result["summary"],indent=2),flush=True)
        if result["summary"]["status"] != "passed": raise RuntimeError("Diagnostic failed; evidence retained, second invocation not submitted")
        results.append(result["summary"])
    atomic_json(dest/"completed.json",{"status":"passed","summaries":results,"training":False,"test_evaluated":False})
