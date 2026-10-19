"""Finish the two-checkpoint P comparison: seeds 0/1, no training, one GPU.

One L40S/96 GiB worker, four fixed 50-episode evaluations, zero retries,
two-hour function cap and a shared 110-minute subprocess deadline.
"""
import json
from pathlib import Path
import shutil
import sys
import time

import modal
from modal_lewam import image as base_image, volume, STORAGE, REMOTE
from lewam.rich_supervision.baseline import episode_successes
from lewam.rich_supervision.provenance import atomic_json, file_sha256, utc_now, verify_source_snapshot
from lewam.rich_supervision.remote_runtime import evidence_bundle, extract_evidence, run_logged, validate_run_id

app = modal.App("lewam-three-seed-reference")
image = base_image.add_local_file(Path(__file__).with_name("modal_lewam.py"), "/root/modal_lewam.py")
SOURCES = {
    "ours": ("p_tc_seed42-20261019-v1", "f6656e2cddeaf3879bad42fffff585238f1896347b8a46ba0d4f76627ac4c7e0"),
    "authors": ("authors_tc_authors-tc-seed42-20261019-v2", "0252daddd9aa19e858c20f64855de52a27e3ba52967223eacb9098c5b2835761"),
}
ORDER = [("authors", 0), ("ours", 0), ("ours", 1), ("authors", 1)]


@app.function(image=image, gpu="L40S", cpu=(8, 8), memory=(98304, 98304),
              volumes={str(STORAGE): volume}, max_containers=1, retries=0,
              timeout=7200, startup_timeout=600, scaledown_window=2, single_use_containers=True)
def evaluate(run_id: str):
    validate_run_id(run_id)
    output = STORAGE / "results/rich_supervision/modal" / run_id / "seed_comparison"
    output.mkdir(parents=True, exist_ok=True)
    with (output / "started.json").open("x") as handle:
        json.dump({"created_at": utc_now(), "training": False, "order": ORDER,
                   "gpu": "L40S", "host_GiB": 96, "timeout_seconds": 7200, "retries": 0}, handle, indent=2)
    volume.commit()
    deadline = time.monotonic() + 6600
    results = []
    try:
        source = verify_source_snapshot(REMOTE, REMOTE / "experiments/rich_supervision/evidence/phase0/upstream_snapshot.json")
        atomic_json(output / "source_verification.json", source)
        if source["status"] != "passed":
            raise RuntimeError("Pinned source verification failed")
        if file_sha256(STORAGE / "datasets/toolhang.h5") != "98a2578938aae6175a1ab1d28ce308bee45ecda1d662f4109998dfe6e04fca0b":
            raise RuntimeError("Dataset hash differs")
        for model, seed in ORDER:
            origin_name, expected = SOURCES[model]
            origin = STORAGE / "checkpoints" / origin_name
            if file_sha256(origin / "lewam_best.pt") != expected:
                raise RuntimeError(f"Checkpoint changed: {model}")
            name = f"{model}_p_seed{seed}_{run_id}"
            checkpoint = STORAGE / "checkpoints" / name
            checkpoint.mkdir(exist_ok=False)
            for filename in ("lewam_best.pt", "lewam_config.json"):
                shutil.copyfile(origin / filename, checkpoint / filename)
            stage = output / f"{model}_seed{seed}"
            stage.mkdir()
            command = [sys.executable, "scripts/eval_lewam.py", "--config-name", "toolhang", f"policy={name}",
                f"seed={seed}", "eval.num_eval=50", "eval.mode=lewam_policy", "eval.full_traj=true", "eval.task_only=true"]
            atomic_json(output / "progress.json", {"status": "running", "current_model": model,
                "current_seed": seed, "completed_evaluations": len(results), "updated_at": utc_now()})
            remaining = int(deadline - time.monotonic())
            if remaining < 120:
                raise TimeoutError("Shared inference budget exhausted")
            receipt = run_logged(command, root=REMOTE, output=stage, name="native_evaluation",
                                 timeout=min(2100, remaining), commit=volume.commit)
            if receipt["status"] != "passed":
                raise RuntimeError(f"Native evaluation failed: {model}, seed {seed}")
            eval_dir = STORAGE / "eval/lewam_policy" / name
            files = list(eval_dir.glob("*_results.txt"))
            if len(files) != 1:
                raise RuntimeError("Expected one native results file")
            flags = episode_successes(files[0].read_text())
            shutil.copyfile(files[0], stage / "native_results.txt")
            videos = {p.name: {"sha256": file_sha256(p), "bytes": p.stat().st_size} for p in eval_dir.glob("*.mp4")}
            if len(videos) != 50:
                raise RuntimeError("Incomplete video export")
            outcome = {"status": "passed", "synthetic": False, "protocol": "P", "training": False,
                "model": model, "seed": seed, "episodes": 50, "successes": sum(flags), "success_rate": sum(flags)/50,
                "episode_successes": flags, "checkpoint_sha256": expected, "source_checkpoint": origin_name,
                "evaluation_dir": str(eval_dir), "elapsed_seconds": receipt["elapsed_seconds"], "native_argv": command}
            atomic_json(stage / "outcome.json", outcome)
            atomic_json(stage / "video_manifest.json", videos)
            results.append(outcome)
            volume.commit()
        summary = {"status": "passed", "synthetic": False, "training": False, "outcomes": results}
    except Exception as exc:
        summary = {"status": "failed", "error": f"{type(exc).__name__}: {exc}", "outcomes": results}
    atomic_json(output / "summary.json", summary)
    atomic_json(output / "progress.json", {"status": summary["status"], "completed_evaluations": len(results), "updated_at": utc_now()})
    volume.commit()
    return {"summary": summary, "bundle": evidence_bundle(output)}


@app.local_entrypoint()
def main(run_id: str = "p-three-seeds-20261019-v1"):
    validate_run_id(run_id)
    destination = Path("experiments/rich_supervision/evidence/modal") / run_id
    destination.mkdir(parents=True, exist_ok=False)
    shutil.copyfile(Path(__file__), destination / "executed_launcher.py")
    call = evaluate.spawn(run_id)
    receipt = {"submitted_at": utc_now(), "call_id": call.object_id, "app_id": app.app_id,
        "run_id": run_id, "order": ORDER, "training": False, "remote_path": str(STORAGE / "results/rich_supervision/modal" / run_id / "seed_comparison")}
    atomic_json(destination / "call.json", receipt)
    print(json.dumps(receipt, indent=2), flush=True)
    result = call.get(timeout=7800)
    extract_evidence(result["bundle"], destination / "seed_comparison")
    print(json.dumps(result["summary"], indent=2))
    if result["summary"]["status"] != "passed":
        raise RuntimeError(result["summary"])
