"""Evaluate the authors' pinned Tool Hang TC release against our existing baseline.

One inference-only L40S job, 50 episodes, seed 42, zero retries, 45 minute cap.
"""
from pathlib import Path
import json
import shutil
import sys

import modal
from modal_lewam import image as base_image, volume, STORAGE, REMOTE, VOLUME_NAME
from lewam.rich_supervision.baseline import episode_successes
from lewam.rich_supervision.provenance import atomic_json, file_sha256, utc_now, verify_source_snapshot
from lewam.rich_supervision.remote_runtime import evidence_bundle, extract_evidence, run_logged, validate_run_id

MODEL_ID = "LeWAM/lewam-toolhang-tc"
REVISION = "2bbc3ab88e3ce5cec0e2479735ec24fedf130853"
WEIGHTS_SHA256 = "0252daddd9aa19e858c20f64855de52a27e3ba52967223eacb9098c5b2835761"
DATA_SHA256 = "98a2578938aae6175a1ab1d28ce308bee45ecda1d662f4109998dfe6e04fca0b"
app = modal.App("lewam-author-checkpoint-inference")
image = base_image.add_local_file(Path(__file__).with_name("modal_lewam.py"), "/root/modal_lewam.py")


@app.function(image=image, gpu="L40S", cpu=(8, 8), memory=(98304, 98304),
              volumes={str(STORAGE): volume}, max_containers=1, retries=0,
              timeout=2700, startup_timeout=600, scaledown_window=2, single_use_containers=True)
def evaluate(run_id: str) -> dict:
    from huggingface_hub import hf_hub_download
    import torch
    from lewam.eval.loaders import load_lewam
    validate_run_id(run_id)
    name = f"authors_tc_{run_id}"
    output = STORAGE / "results/rich_supervision/modal" / run_id / "author_eval"
    output.mkdir(parents=True, exist_ok=True)
    with (output / "started.json").open("x") as handle:
        json.dump({"created_at": utc_now(), "model_id": MODEL_ID, "revision": REVISION,
                   "training": False, "episodes": 50, "seed": 42, "automatic_retries": 0}, handle, indent=2)
    volume.commit()
    try:
        verification = verify_source_snapshot(REMOTE, REMOTE / "experiments/rich_supervision/evidence/phase0/upstream_snapshot.json")
        atomic_json(output / "source_verification.json", verification)
        if verification["status"] != "passed":
            raise RuntimeError("Pinned evaluator source differs")
        if file_sha256(STORAGE / "datasets/toolhang.h5") != DATA_SHA256:
            raise RuntimeError("Evaluation data differs from our baseline")
        checkpoint = STORAGE / "checkpoints" / name
        checkpoint.mkdir(exist_ok=False)
        for filename in ("lewam_best.pt", "lewam_config.json", "README.md"):
            hf_hub_download(MODEL_ID, filename, revision=REVISION, local_dir=str(checkpoint), token=False)
        if file_sha256(checkpoint / "lewam_best.pt") != WEIGHTS_SHA256:
            raise RuntimeError("Author weights fail published SHA-256")
        cfg = json.loads((checkpoint / "lewam_config.json").read_text())
        ours_dir = STORAGE / "checkpoints/p_tc_seed42-20261019-v1"
        ours = json.loads((ours_dir / "lewam_config.json").read_text())
        if cfg.get("goal_type") != "none" or cfg.get("views") != ["pixels"]:
            raise RuntimeError("Expected scene-only, goal-free task-completion model")
        differences = {key: {"authors": cfg.get(key), "ours": ours.get(key)}
                       for key in sorted(cfg.keys() | ours.keys()) if cfg.get(key) != ours.get(key)}
        model, _ = load_lewam(name)
        if not all(torch.isfinite(p).all() for p in model.parameters()):
            raise RuntimeError("Nonfinite released model parameters")
        del model
        manifest = {"model_id": MODEL_ID, "revision": REVISION, "checkpoint_sha256": WEIGHTS_SHA256,
            "files": {p.name: {"sha256": file_sha256(p), "bytes": p.stat().st_size}
                      for p in checkpoint.iterdir() if p.is_file()}, "strict_load": "passed",
            "dataset_sha256": DATA_SHA256, "config_differences": differences,
            "our_checkpoint_sha256": file_sha256(ours_dir / "lewam_best.pt")}
        atomic_json(output / "release_manifest.json", manifest)
        shutil.copyfile(checkpoint / "lewam_config.json", output / "author_config.json")
        shutil.copyfile(ours_dir / "lewam_config.json", output / "our_config.json")
        atomic_json(output / "gpu.json", {"device": torch.cuda.get_device_name(0),
            "torch": torch.__version__, "cuda": torch.version.cuda, "host_memory_GiB": 96})
        # Reconstruct the exact seeded draw using the same pinned upstream sampler.
        sampling_code = """import json
from lewam.eval.episodes import get_dataset, sample_eval_episodes
d = get_dataset('toolhang', [])
episodes, starts, offsets = sample_eval_episodes(d, 50, 42, 50, full_traj=True)
print(json.dumps({'episodes': episodes, 'starts': starts, 'goal_offsets': offsets, 'budgets': [2*x for x in offsets]}))
"""
        import subprocess
        sample = subprocess.run([sys.executable, "-c", sampling_code], cwd=REMOTE,
                                capture_output=True, text=True, check=True, timeout=180)
        selection = json.loads(sample.stdout.strip().splitlines()[-1])
        atomic_json(output / "episode_selection.json", {"seed": 42, "source": "pinned upstream sample_eval_episodes",
            "same_draw_for_both_checkpoints": True, **selection})
        command = [sys.executable, "scripts/eval_lewam.py", "--config-name", "toolhang", f"policy={name}",
            "seed=42", "eval.num_eval=50", "eval.mode=lewam_policy", "eval.full_traj=true", "eval.task_only=true"]
        atomic_json(output / "progress.json", {"status": "running", "phase": "inference", "updated_at": utc_now()})
        volume.commit()
        receipt = run_logged(command, root=REMOTE, output=output, name="tc_evaluation", timeout=2100, commit=volume.commit)
        if receipt["status"] != "passed":
            raise RuntimeError("Author checkpoint evaluation failed; inspect log")
        eval_dir = STORAGE / "eval/lewam_policy" / name
        results = list(eval_dir.glob("*_results.txt"))
        if len(results) != 1:
            raise RuntimeError("Expected exactly one native result")
        flags = episode_successes(results[0].read_text())
        shutil.copyfile(results[0], output / results[0].name)
        videos = {p.name: {"bytes": p.stat().st_size, "sha256": file_sha256(p)} for p in sorted(eval_dir.glob("*.mp4"))}
        if len(videos) != 50:
            raise RuntimeError("Expected 50 inference videos")
        atomic_json(output / "video_manifest.json", {"volume": VOLUME_NAME, "directory": str(eval_dir), "files": videos})
        outcome = {"status": "passed", "synthetic": False, "training": False, "model_id": MODEL_ID,
            "revision": REVISION, "checkpoint_sha256": WEIGHTS_SHA256, "seed": 42, "episodes": 50,
            "successes": sum(flags), "success_rate": sum(flags)/50, "episode_successes": flags,
            "native_argv": command, "evaluation_dir": str(eval_dir), "elapsed_seconds": receipt["elapsed_seconds"]}
        atomic_json(output / "outcome.json", outcome)
        summary = {"status": "passed", "outcome": outcome}
    except Exception as exc:
        summary = {"status": "failed", "error": f"{type(exc).__name__}: {exc}"}
    atomic_json(output / "progress.json", {"status": summary["status"], "updated_at": utc_now()})
    atomic_json(output / "summary.json", summary)
    volume.commit()
    return {"summary": summary, "bundle": evidence_bundle(output)}


@app.local_entrypoint()
def main(run_id: str = "authors-tc-seed42-20261019-v1"):
    validate_run_id(run_id)
    target = Path("experiments/rich_supervision/evidence/modal") / run_id
    target.mkdir(parents=True, exist_ok=False)
    shutil.copyfile(Path(__file__), target / "modal_checkpoint_eval.py")
    call = evaluate.spawn(run_id)
    receipt = {"submitted_at": utc_now(), "call_id": call.object_id, "app_id": app.app_id,
        "run_id": run_id, "training": False, "model_id": MODEL_ID, "revision": REVISION,
        "remote_path": str(STORAGE / "results/rich_supervision/modal" / run_id / "author_eval")}
    atomic_json(target / "call.json", receipt)
    print(json.dumps(receipt, indent=2), flush=True)
    result = call.get(timeout=3300)
    extract_evidence(result["bundle"], target / "author_eval")
    print(json.dumps(result["summary"], indent=2))
    if result["summary"]["status"] != "passed":
        raise RuntimeError(result["summary"])
