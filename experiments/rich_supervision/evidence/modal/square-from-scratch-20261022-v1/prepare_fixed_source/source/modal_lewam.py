"""Bounded LeWAM data/setup and GPU smoke jobs using the existing Modal account.

Run with the Modal Python environment already used by the RLM project:
    python -m modal run modal_lewam.py --stage bootstrap
No web service or minimum idle GPU allocation is deployed.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
from uuid import uuid4

import modal

ROOT = Path(__file__).resolve().parent
REMOTE = Path("/root/lewam")
if not (ROOT / "pyproject.toml").exists():
    ROOT = REMOTE
sys.path.insert(0, str(ROOT))
from lewam.rich_supervision.remote_runtime import (
    DEXMIMICGEN_SHA, ROBOMIMIC_SHA, UPSTREAM_SHA, acquire_toolhang, decode_frames,
    evaluation_smoke_command, evidence_bundle, extract_evidence, run_logged,
    training_smoke_command, training_profile_command, validate_run_id,
)
from lewam.rich_supervision.provenance import atomic_json, file_sha256, utc_now, verify_source_snapshot
from lewam.rich_supervision.baseline import (
    BASELINE_TIMEOUT, TRAIN_TIMEOUT, EVAL_TIMEOUT, evaluation_command as baseline_evaluation_command,
    training_command as baseline_training_command, training_progress, require_complete, run_name as baseline_run_name,
    archive_incomplete_evaluation, episode_successes,
)

APP_NAME = "lewam-rich-supervision"
VOLUME_NAME = "lewam-rich-supervision-storage"
STORAGE = Path("/vol/lewam")
app = modal.App(APP_NAME)
volume = modal.Volume.from_name(VOLUME_NAME, create_if_missing=True)

# Use the upstream Python/CUDA family, with explicit robot-simulator revisions.
# Image construction and downloads occur remotely, using Modal's network.
image = (
    modal.Image.debian_slim(python_version="3.11")
    .apt_install("git", "build-essential", "libegl1", "libgles2", "libgl1", "libgl1-mesa-dri",
                 "libglib2.0-0", "libglfw3", "libosmesa6", "ffmpeg")
    .pip_install("torch==2.8.0", "torchvision==0.23.0", index_url="https://download.pytorch.org/whl/cu128")
    .pip_install("cmake<4")
    .pip_install_from_pyproject(str(ROOT / "pyproject.toml"))
    .pip_install("huggingface_hub", "h5py", "hdf5plugin", "pytest")
    .run_commands(
        "git clone https://github.com/MinghaoFu/lewam.git /root/lewam",
        f"git -C /root/lewam checkout {UPSTREAM_SHA}",
        "python -m pip install --no-deps -e /root/lewam",
        f"python -m pip install --no-deps 'robomimic @ git+https://github.com/ARISE-Initiative/robomimic@{ROBOMIMIC_SHA}'",
        "git clone https://github.com/NVlabs/dexmimicgen.git /opt/dexmimicgen",
        f"git -C /opt/dexmimicgen checkout {DEXMIMICGEN_SHA}",
        "python -m pip install --no-deps -e /opt/dexmimicgen",
    )
    .env({"PYTHONPATH": str(REMOTE), "STABLEWM_HOME": str(STORAGE), "MUJOCO_GL": "egl",
          "PYOPENGL_PLATFORM": "egl", "NVIDIA_DRIVER_CAPABILITIES": "compute,utility,graphics",
          "HF_HOME": str(STORAGE / "hf_cache"), "HF_HUB_DISABLE_TELEMETRY": "1",
          "PYTHONUNBUFFERED": "1"})
    .add_local_dir(ROOT / "lewam/rich_supervision", str(REMOTE / "lewam/rich_supervision"))
    .add_local_dir(ROOT / "scripts/rich", str(REMOTE / "scripts/rich"))
    .add_local_dir(ROOT / "experiments/rich_supervision", str(REMOTE / "experiments/rich_supervision"),
                   ignore=["**"] if os.environ.get("LEWAM_RUNTIME_MINIMAL") == "1" else [])
)
if os.environ.get("LEWAM_RUNTIME_MINIMAL") == "1":
    # Runtime jobs need fixed contracts and the protected-source manifest, not
    # accumulated report figures, browser screenshots or historical receipts.
    for relative in ["evidence/phase0/upstream_snapshot.json", "SELF_RECOVERY_FIT.json",
                     "SELF_RECOVERY_FIT_RUN.md", "SELF_RECOVERY_RUN.md", "RECOVERY_LOCATION_RUN.md", "PRESERVATION_EXPANSION_RUN.md"]:
        image = image.add_local_file(ROOT / "experiments/rich_supervision" / relative,
                                     str(REMOTE / "experiments/rich_supervision" / relative))


def _start(run_id: str, stage: str) -> Path:
    validate_run_id(run_id)
    output = STORAGE / "results/rich_supervision/modal" / run_id / stage
    output.mkdir(parents=True, exist_ok=True)
    with (output / "started.json").open("x") as handle:
        json.dump({"created_at": utc_now(), "stage": stage, "run_id": run_id,
                   "volume": VOLUME_NAME, "upstream_sha": UPSTREAM_SHA}, handle, indent=2)
    volume.commit()
    return output


def _finish(output: Path, summary: dict) -> dict:
    summary.update(volume=VOLUME_NAME, remote_evidence_path=str(output))
    atomic_json(output / "summary.json", summary)
    volume.commit()
    return {"summary": summary, "bundle": evidence_bundle(output)}


@app.function(image=image, cpu=(4, 4), memory=(16384, 16384),
              volumes={str(STORAGE): volume}, max_containers=1, retries=0,
              timeout=2400, startup_timeout=600, scaledown_window=2, single_use_containers=True)
def prepare(run_id: str) -> dict:
    from lewam.rich_supervision.audit import probe_runtime
    from lewam.rich_supervision.inspection import inspect_hdf5
    output = _start(run_id, "prepare")
    try:
        source = verify_source_snapshot(REMOTE, REMOTE / "experiments/rich_supervision/evidence/phase0/upstream_snapshot.json")
        atomic_json(output / "source_verification.json", source)
        if source["status"] != "passed":
            raise RuntimeError("Remote source does not match the pinned snapshot")
        atomic_json(output / "runtime_imports.json", probe_runtime(sys.executable, REMOTE))
        packages = run_logged([sys.executable, "-m", "pip", "freeze", "--all"], root=REMOTE,
                              output=output, name="environment_freeze", timeout=60, commit=volume.commit)
        if packages["status"] != "passed":
            raise RuntimeError("Cannot record the runtime environment")
        # Upstream deliberately installs robot packages without their old pinned
        # dependencies. Retain pip-check findings; actual import/simulator tests
        # determine compatibility instead of silently loosening upstream pins.
        run_logged([sys.executable, "-m", "pip", "check"], root=REMOTE,
                   output=output, name="dependency_check", timeout=60, commit=volume.commit)
        acquisition = acquire_toolhang(STORAGE)
        atomic_json(output / "dataset_acquisition.json", acquisition)
        volume.commit()
        inspection = inspect_hdf5(acquisition["path"], expected_sha256=acquisition["sha256"])
        atomic_json(output / "dataset_inspection.json", inspection)
        if inspection["status"] != "passed":
            raise RuntimeError("Benchmark inspection failed; see exact error receipt")
        decoded = decode_frames(REMOTE, STORAGE, acquisition, output=output, commit=volume.commit)
        atomic_json(output / "decoded_frames.json", decoded)
        if decoded["status"] != "passed":
            raise RuntimeError("Benchmark decompression failed")
        tests = run_logged([sys.executable, "-m", "pytest", "tests/test_decompressed_data.py", "-q"],
                           root=REMOTE, output=output, name="upstream_data_tests", timeout=180, commit=volume.commit)
        if tests["status"] != "passed":
            raise RuntimeError("Upstream data tests failed")
        return _finish(output, {"status": "passed", "stage": "prepare", "synthetic": False,
            "dataset": acquisition, "episode_count": inspection["episode_count"],
            "scope": "Benchmark acquired/decoded and runtime recorded; no training or control score"})
    except Exception as exc:
        return _finish(output, {"status": "failed", "stage": "prepare", "error": f"{type(exc).__name__}: {exc}"})


@app.function(image=image, gpu="L4", cpu=(4, 4), memory=(32768, 32768),
              volumes={str(STORAGE): volume}, max_containers=1, retries=0,
              timeout=1200, startup_timeout=600, scaledown_window=2, single_use_containers=True)
def smoke(run_id: str) -> dict:
    output = _start(run_id, "smoke")
    try:
        import torch
        if not (STORAGE / "datasets/toolhang_source_manifest.json").is_file() or not (STORAGE / "decomp/toolhang/source_fingerprint.json").is_file():
            raise RuntimeError("Run the prepare stage before requesting a GPU smoke job")
        if not torch.cuda.is_available():
            raise RuntimeError("Modal GPU worker cannot access CUDA")
        torch.ones(1, device="cuda").sum().item()
        atomic_json(output / "gpu.json", {"device": torch.cuda.get_device_name(0),
            "vram_bytes": torch.cuda.get_device_properties(0).total_memory,
            "torch": torch.__version__, "cuda": torch.version.cuda})
        simulator = run_logged([sys.executable, "scripts/check_envs.py", "toolhang"],
            root=REMOTE, output=output, name="toolhang_simulator", timeout=180, commit=volume.commit)
        if simulator["status"] != "passed":
            raise RuntimeError("Tool Hang reset/render/step failed")
        training = run_logged(training_smoke_command(STORAGE, run_id), root=REMOTE,
            output=output, name="tc_training_smoke", timeout=540, commit=volume.commit)
        if training["status"] != "passed":
            raise RuntimeError("Bounded TC training smoke failed")
        checkpoint_dir = STORAGE / "checkpoints" / f"smoke_tc_{run_id}"
        checkpoints = {p.name: {"sha256": file_sha256(p), "bytes": p.stat().st_size}
                       for p in checkpoint_dir.glob("*.pt")}
        if "lewam_best.pt" not in checkpoints:
            raise RuntimeError("Training smoke produced no best checkpoint")
        atomic_json(output / "checkpoint_manifest.json", checkpoints)
        evaluation = run_logged(evaluation_smoke_command(run_id), root=REMOTE,
            output=output, name="tc_evaluation_smoke", timeout=360, commit=volume.commit)
        if evaluation["status"] != "passed":
            raise RuntimeError("Two-episode TC evaluation smoke failed")
        return _finish(output, {"status": "passed", "stage": "smoke", "synthetic": False,
            "planned_training_updates": 16, "evaluation_episodes": 2, "checkpoint_dir": str(checkpoint_dir),
            "scope": "GPU/simulator/trainer/evaluator engineering smoke; not a trained TC baseline or paper-comparable success estimate"})
    except Exception as exc:
        return _finish(output, {"status": "failed", "stage": "smoke", "error": f"{type(exc).__name__}: {exc}"})


@app.function(image=image, gpu="L4", cpu=(4, 4), memory=(32768, 32768),
              volumes={str(STORAGE): volume}, max_containers=1, retries=0,
              timeout=900, startup_timeout=600, scaledown_window=2, single_use_containers=True)
def profile(run_id: str) -> dict:
    output = _start(run_id, "profile")
    try:
        source = verify_source_snapshot(REMOTE, REMOTE / "experiments/rich_supervision/evidence/phase0/upstream_snapshot.json")
        atomic_json(output / "source_verification.json", source)
        if source["status"] != "passed":
            raise RuntimeError("Upstream source verification failed")
        acquisition = json.loads((STORAGE / "datasets/toolhang_source_manifest.json").read_text())
        fingerprint = json.loads((STORAGE / "decomp/toolhang/source_fingerprint.json").read_text())
        if acquisition["status"] != "passed" or fingerprint["source_sha256"] != acquisition["sha256"]:
            raise RuntimeError("Prepared dataset/decompression manifests do not agree")
        atomic_json(output / "dataset_source.json", acquisition)
        training = run_logged(training_profile_command(STORAGE, run_id, output), root=REMOTE,
            output=output, name="tc_profile", timeout=660, commit=volume.commit)
        if training["status"] != "passed":
            raise RuntimeError("Sustained TC profile failed; inspect preserved logs")
        checkpoint_dir = STORAGE / "checkpoints" / f"profile_tc_{run_id}"
        checkpoints = {p.name: {"sha256": file_sha256(p), "bytes": p.stat().st_size}
                       for p in checkpoint_dir.glob("*.pt")}
        if "lewam_best.pt" not in checkpoints:
            raise RuntimeError("Profile did not produce a best checkpoint")
        atomic_json(output / "checkpoint_manifest.json", checkpoints)
        commit_start = time.perf_counter()
        volume.commit()
        atomic_json(output / "final_volume_commit.json", {"elapsed_seconds": time.perf_counter() - commit_start,
            "scope": "Final commit after periodic commits; not an isolated per-epoch flush benchmark"})
        measured = json.loads((output / "profile.json").read_text())
        return _finish(output, {"status": "passed", "stage": "profile", "synthetic": False,
            "training_updates": measured["batches"]["train"]["observed_total_batches"],
            "steady_training_updates": measured["batches"]["train"]["total_seconds"]["count"],
            "scope": "Bounded sustained throughput and resource profile; full TC baseline remains untrained"})
    except Exception as exc:
        return _finish(output, {"status": "failed", "stage": "profile", "error": f"{type(exc).__name__}: {exc}"})


@app.function(image=image, gpu="L4", cpu=(4, 4), memory=(32768, 32768),
              volumes={str(STORAGE): volume}, max_containers=1, retries=0,
              timeout=BASELINE_TIMEOUT, startup_timeout=600, scaledown_window=2, single_use_containers=True)
def baseline(run_id: str) -> dict:
    output = _start(run_id, "baseline")
    phase = "validating_inputs"
    name = baseline_run_name(run_id)
    local_run = Path("/tmp/lewam_p") / name
    checkpoint_dir = STORAGE / "checkpoints" / name

    def heartbeat():
        log = output / "tc_training.log"
        progress = training_progress(log.read_text(errors="replace")) if log.exists() else {}
        receipt = {"updated_at": utc_now(), "status": "running", "phase": phase,
                   "run_name": name, "checkpoint_dir": str(checkpoint_dir), **progress}
        try:
            gpu = subprocess.run(["nvidia-smi", "--query-gpu=utilization.gpu,memory.used",
                "--format=csv,noheader,nounits"], capture_output=True, text=True, check=True, timeout=5)
            receipt["gpu_util_percent"], receipt["gpu_used_MiB"] = [float(v.strip()) for v in gpu.stdout.strip().splitlines()[0].split(",")]
        except (OSError, ValueError, subprocess.SubprocessError) as exc:
            receipt["gpu_probe_error"] = type(exc).__name__
        for filename in ("train_config.yaml", "lewam_config.json"):
            if (local_run / filename).exists():
                shutil.copyfile(local_run / filename, output / filename)
        atomic_json(output / "progress.json", receipt)
        volume.commit()

    try:
        import torch
        heartbeat()
        source = verify_source_snapshot(REMOTE, REMOTE / "experiments/rich_supervision/evidence/phase0/upstream_snapshot.json")
        atomic_json(output / "source_verification.json", source)
        if source["status"] != "passed":
            raise RuntimeError("Upstream source verification failed")
        acquisition = json.loads((STORAGE / "datasets/toolhang_source_manifest.json").read_text())
        fingerprint = json.loads((STORAGE / "decomp/toolhang/source_fingerprint.json").read_text())
        protocol = json.loads((REMOTE / "experiments/rich_supervision/protocol.json").read_text())
        if (acquisition["status"] != "passed" or acquisition["sha256"] != protocol["dataset"]["sha256"]
                or acquisition["revision"] != protocol["dataset"]["revision"]
                or fingerprint["source_sha256"] != acquisition["sha256"]):
            raise RuntimeError("Prepared dataset differs from the frozen protocol")
        atomic_json(output / "dataset_source.json", acquisition)
        if file_sha256(STORAGE / "datasets/toolhang.h5") != acquisition["sha256"]:
            raise RuntimeError("Dataset bytes changed after acquisition")
        phase = "validating_decoded_frames"
        heartbeat()
        if file_sha256(STORAGE / "decomp/toolhang/pixels.npy") != fingerprint["decoded_sha256"]:
            raise RuntimeError("Decoded bytes changed after preparation")
        if not torch.cuda.is_available():
            raise RuntimeError("Baseline worker has no CUDA device")
        torch.ones(1, device="cuda").sum().item()
        atomic_json(output / "gpu.json", {"device": torch.cuda.get_device_name(0),
            "torch": torch.__version__, "cuda": torch.version.cuda})
        if local_run.exists():
            raise FileExistsError(f"Refuse to reuse local run: {local_run}")
        checkpoint_dir.mkdir(parents=True, exist_ok=False)
        atomic_json(output / "execution_plan.json", {"run_name": name, "training": baseline_training_command(STORAGE, run_id),
            "evaluation": baseline_evaluation_command(run_id), "function_timeout_seconds": BASELINE_TIMEOUT,
            "training_timeout_seconds": TRAIN_TIMEOUT, "evaluation_timeout_seconds": EVAL_TIMEOUT,
            "resume": False, "automatic_retries": 0, "epoch_checkpoint_sync": "Upstream durable_sync uses temporary files and atomic replace on persistent Volume"})
        phase = "training"
        heartbeat()
        training = run_logged(baseline_training_command(STORAGE, run_id), root=REMOTE,
            output=output, name="tc_training", timeout=TRAIN_TIMEOUT, commit=heartbeat)
        if training["status"] != "passed":
            raise RuntimeError("Full TC training failed; preserved receipts identify the cause")
        state = torch.load(checkpoint_dir / "lewam_full.pt", map_location="cpu", weights_only=False)
        progress = training_progress((output / "tc_training.log").read_text())
        require_complete(progress, checkpoint_epoch=state["epoch"], collapse_marker=(local_run / "collapse_killed").exists())
        if not all(torch.isfinite(value).all().item() for value in state["model"].values()):
            raise RuntimeError("Final model checkpoint contains nonfinite values")
        del state
        checkpoints = {p.name: {"sha256": file_sha256(p), "bytes": p.stat().st_size}
                       for p in checkpoint_dir.glob("*.pt")}
        if "lewam_best.pt" not in checkpoints:
            raise RuntimeError("Full run has no best checkpoint")
        atomic_json(output / "checkpoint_manifest.json", checkpoints)
        phase = "evaluation"
        heartbeat()
        evaluation = run_logged(baseline_evaluation_command(run_id), root=REMOTE,
            output=output, name="tc_evaluation", timeout=EVAL_TIMEOUT, commit=heartbeat)
        if evaluation["status"] != "passed":
            raise RuntimeError("50-episode TC evaluation failed")
        eval_dir = STORAGE / "eval/lewam_policy" / name
        for path in eval_dir.glob("*.txt"):
            shutil.copyfile(path, output / path.name)
        atomic_json(output / "progress.json", {"updated_at": utc_now(), "status": "completed",
            "phase": "completed", "epochs_completed": 120, "evaluation_episodes": 50})
        return _finish(output, {"status": "passed", "stage": "baseline", "synthetic": False,
            "run_name": name, "epochs_completed": 120, "evaluation_episodes": 50,
            "checkpoint_dir": str(checkpoint_dir), "evaluation_dir": str(eval_dir),
            "scope": "P seed-42 full TC training and initial native-task evaluation; Q/teacher experiments not launched"})
    except Exception as exc:
        atomic_json(output / "progress.json", {"updated_at": utc_now(), "status": "failed", "phase": phase,
            "error": f"{type(exc).__name__}: {exc}"})
        return _finish(output, {"status": "failed", "stage": "baseline", "phase": phase,
            "error": f"{type(exc).__name__}: {exc}"})


@app.function(image=image, gpu="L40S", cpu=(8, 8), memory=(98304, 98304),
              volumes={str(STORAGE): volume}, max_containers=1, retries=0,
              timeout=5400, startup_timeout=600, scaledown_window=2, single_use_containers=True)
def baseline_eval(run_id: str, trained_run_id: str) -> dict:
    """Recover the originally authorized 50 episodes without any training."""
    output = _start(run_id, "baseline_eval")
    name = baseline_run_name(trained_run_id)
    checkpoint_dir = STORAGE / "checkpoints" / name
    original = STORAGE / "results/rich_supervision/modal" / trained_run_id / "baseline"

    def heartbeat():
        receipt = {"updated_at": utc_now(), "status": "running", "phase": "evaluation",
                   "trained_run_name": name, "training_repeated": False}
        try:
            gpu = subprocess.run(["nvidia-smi", "--query-gpu=utilization.gpu,memory.used",
                "--format=csv,noheader,nounits"], capture_output=True, text=True, check=True, timeout=5)
            receipt["gpu_util_percent"], receipt["gpu_used_MiB"] = [float(v.strip()) for v in gpu.stdout.strip().splitlines()[0].split(",")]
        except (OSError, ValueError, subprocess.SubprocessError) as exc:
            receipt["gpu_probe_error"] = type(exc).__name__
        atomic_json(output / "progress.json", receipt)
        volume.commit()

    try:
        import torch
        source = verify_source_snapshot(REMOTE, REMOTE / "experiments/rich_supervision/evidence/phase0/upstream_snapshot.json")
        atomic_json(output / "source_verification.json", source)
        if source["status"] != "passed":
            raise RuntimeError("Pinned source verification failed")
        expected = json.loads((original / "checkpoint_manifest.json").read_text())
        actual = {p.name: {"bytes": p.stat().st_size, "sha256": file_sha256(p)}
                  for p in checkpoint_dir.glob("*.pt")}
        if actual != expected or "lewam_best.pt" not in actual:
            raise RuntimeError("Trained checkpoints changed since the completed training run")
        atomic_json(output / "checkpoint_manifest.json", actual)
        state = torch.load(checkpoint_dir / "lewam_full.pt", map_location="cpu", weights_only=False)
        require_complete(training_progress((original / "tc_training.log").read_text()),
                         checkpoint_epoch=state["epoch"], collapse_marker=False)
        del state
        atomic_json(output / "gpu.json", {"device": torch.cuda.get_device_name(0),
            "vram_bytes": torch.cuda.get_device_properties(0).total_memory,
            "torch": torch.__version__, "cuda": torch.version.cuda,
            "host_memory_request_GiB": 96, "cpu_physical_cores": 8})
        eval_dir = STORAGE / "eval/lewam_policy" / name
        archive = archive_incomplete_evaluation(eval_dir, run_id)
        atomic_json(output / "recovery_plan.json", {"trained_run_id": trained_run_id,
            "checkpoint_sha256": actual["lewam_best.pt"]["sha256"], "training_repeated": False,
            "reason": "Original worker SIGKILL/137 during 50-environment evaluation; probable host-memory exhaustion",
            "resource_change": "L4/32GiB/4CPU to L40S/96GiB/8CPU; native evaluation argv unchanged",
            "archived_incomplete_evaluation": str(archive) if archive else None,
            "evaluation": baseline_evaluation_command(trained_run_id)})
        heartbeat()
        command = run_logged(baseline_evaluation_command(trained_run_id), root=REMOTE,
            output=output, name="tc_evaluation", timeout=4500, commit=heartbeat)
        if command["status"] != "passed":
            raise RuntimeError("Evaluation recovery failed; inspect preserved logs")
        results = list(eval_dir.glob("*_results.txt"))
        if len(results) != 1:
            raise RuntimeError("Expected one native evaluation results file")
        values = episode_successes(results[0].read_text())
        shutil.copyfile(results[0], output / results[0].name)
        outcome = {"status": "passed", "synthetic": False, "trained_run_name": name,
            "seed": 42, "episodes": 50, "successes": sum(values), "success_rate": sum(values) / len(values),
            "episode_successes": values, "checkpoint_sha256": actual["lewam_best.pt"]["sha256"],
            "native_argv": baseline_evaluation_command(trained_run_id)}
        atomic_json(output / "outcome.json", outcome)
        atomic_json(output / "progress.json", {"updated_at": utc_now(), "status": "completed",
            "phase": "completed", "evaluation_episodes": 50, "training_repeated": False})
        return _finish(output, {"status": "passed", "stage": "baseline_eval", "synthetic": False,
            "trained_run_name": name, "training_repeated": False, "outcome": outcome})
    except Exception as exc:
        atomic_json(output / "progress.json", {"updated_at": utc_now(), "status": "failed",
            "phase": "evaluation", "error": f"{type(exc).__name__}: {exc}"})
        return _finish(output, {"status": "failed", "stage": "baseline_eval", "error": f"{type(exc).__name__}: {exc}"})


@app.local_entrypoint()
def main(stage: str = "bootstrap", output_dir: str = "experiments/rich_supervision/evidence/modal",
         run_id: str = "", dry_run: bool = False, trained_run_id: str = ""):
    if stage not in {"prepare", "smoke", "bootstrap", "profile", "baseline", "baseline_eval"}:
        raise ValueError("Choose prepare, smoke, bootstrap, profile, baseline, or baseline_eval")
    if stage == "baseline_eval":
        validate_run_id(trained_run_id)
    run_id = validate_run_id(run_id or f"bootstrap-{uuid4().hex}")
    if dry_run:
        print(json.dumps({"stage": stage, "run_id": run_id, "volume": VOLUME_NAME,
            "profile_command": training_profile_command(STORAGE, run_id, STORAGE / "results/rich_supervision/modal" / run_id / "profile")
                if stage == "profile" else None,
            "baseline_training": baseline_training_command(STORAGE, run_id) if stage == "baseline" else None,
            "baseline_evaluation": baseline_evaluation_command(run_id) if stage == "baseline" else None,
            "recovery_evaluation": baseline_evaluation_command(trained_run_id) if stage == "baseline_eval" else None,
            "remote_functions_submitted": False}, indent=2))
        return
    destination = Path(output_dir) / run_id
    destination.mkdir(parents=True, exist_ok=False)
    sources = [ROOT / "modal_lewam.py", *sorted((ROOT / "lewam/rich_supervision").glob("*.py")),
               *sorted((ROOT / "scripts/rich").glob("*.py"))]
    source_manifest = {}
    for path in sources:
        relative = path.relative_to(ROOT)
        target = destination / "source" / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(path.read_bytes())
        source_manifest[str(relative)] = file_sha256(path)
    atomic_json(destination / "source/source_manifest.json", source_manifest)
    if stage == "baseline":
        call = baseline.spawn(run_id)
        receipt = {"submitted_at": utc_now(), "stage": stage, "run_id": run_id, "run_name": baseline_run_name(run_id),
            "call_id": call.object_id, "app_id": app.app_id, "volume": VOLUME_NAME, "status": "submitted",
            "launch_mode": "submit_only; invoke modal run --detach so work survives local exit",
            "remote_evidence_path": str(STORAGE / "results/rich_supervision/modal" / run_id / "baseline")}
        atomic_json(destination / "baseline_call.json", receipt)
        print(json.dumps(receipt, indent=2))
        return
    stages = ["prepare", "smoke"] if stage == "bootstrap" else [stage]
    for current in stages:
        function = {"prepare": prepare, "smoke": smoke, "profile": profile, "baseline_eval": baseline_eval}[current]
        call = function.spawn(run_id, trained_run_id) if current == "baseline_eval" else function.spawn(run_id)
        atomic_json(destination / f"{current}_call.json", {"stage": current, "run_id": run_id,
            "call_id": call.object_id, "volume": VOLUME_NAME, "status": "submitted"})
        try:
            result = call.get(timeout=6060 if current == "baseline_eval" else 3060 if current == "prepare" else 1860)
        except BaseException:
            call.cancel(terminate_containers=True)
            raise
        extract_evidence(result["bundle"], destination / current)
        print(json.dumps(result["summary"], indent=2))
        if result["summary"]["status"] != "passed":
            raise RuntimeError(f"Remote {current} failed; receipts saved under {destination}")
