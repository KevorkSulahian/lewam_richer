"""Profile two bounded epochs of the unchanged TC trainer on the real dataset."""

from __future__ import annotations

import argparse
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
import threading
import time

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from lewam.rich_supervision.profiling import TrainerProfiler, process_tree_memory, summarize_batches
from lewam.rich_supervision.provenance import atomic_json, file_sha256, utc_now
from lewam.rich_supervision.remote_runtime import validate_run_id


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--storage", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--steps-per-epoch", type=int, default=128)
    parser.add_argument("--dry-run", action="store_true", help="Print bounded work without loading Torch, data, or a GPU")
    args = parser.parse_args()
    validate_run_id(args.run_id)
    if not 116 <= args.steps_per_epoch <= 256:
        parser.error("Use 116..256 steps per epoch for a bounded sustained profile")
    overrides = [f"dataset_path={args.storage / 'datasets/toolhang.h5'}", f"run_name=profile_tc_{args.run_id}",
                 "seed=42", "data.load_in_ram=false", "data.num_workers=4", "data.prefetch_factor=2",
                 "train.epochs=2", f"train.steps_per_epoch={args.steps_per_epoch}", "resume=false"]
    if args.dry_run:
        print(json.dumps({"status": "dry_run", "config": "tc", "overrides": overrides,
                          "training_updates": 2 * args.steps_per_epoch,
                          "steady_updates_after_warmup": 2 * (args.steps_per_epoch - 16),
                          "output": str(args.output)}, indent=2))
        return
    args.output.mkdir(parents=True, exist_ok=True)
    os.environ["STABLEWM_HOME"] = str(args.storage)

    import h5py
    import numpy as np
    import torch
    import hdf5plugin  # noqa: F401
    from hydra import compose, initialize_config_dir
    from omegaconf import OmegaConf

    spec = importlib.util.spec_from_file_location("upstream_tc_trainer", ROOT / "scripts/train_lewam.py")
    trainer = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(trainer)
    with initialize_config_dir(version_base="1.3", config_dir=str(ROOT / "configs/train")):
        cfg = compose(config_name="tc", overrides=overrides)
    run_dir = Path(cfg.run_dir)
    if run_dir.exists():
        raise FileExistsError(f"Refuse to reuse an existing checkpoint directory: {run_dir}")
    (args.output / "resolved_train_config.yaml").write_text(OmegaConf.to_yaml(cfg, resolve=True))

    # Fixed indexing uses a local NumPy generator, leaving trainer RNG untouched.
    dataset = args.storage / "datasets/toolhang.h5"
    with h5py.File(dataset, "r") as source:
        offsets, lengths = source["ep_offset"][:], source["ep_len"][:]
        indices = sorted(set(np.random.default_rng(20261018).integers(0, len(source["pixels"]), 64).tolist()
                             + offsets.tolist() + (offsets + lengths - 1).tolist()))
        decoded = np.load(args.storage / "decomp/toolhang/pixels.npy", mmap_mode="r")
        for index in indices:
            original = np.asarray(source["pixels"][index])
            frame = decoded[index]
            if original.shape[-1] == 3:
                original = np.moveaxis(original, -1, 0)
            if not np.array_equal(original, frame):
                raise ValueError(f"HDF5/decompressed frame mismatch at row {index}")
    atomic_json(args.output / "frame_equivalence.json", {"status": "passed", "rows_checked": len(indices),
                "indices": indices, "scope": "All episode boundaries plus 64 fixed random rows; bytewise RGB equality"})

    telemetry, stop = [], threading.Event()
    started = time.perf_counter()

    def monitor():
        while not stop.is_set():
            sample = {"elapsed_seconds": time.perf_counter() - started}
            for key in ("memory.current", "memory.peak"):
                path = Path("/sys/fs/cgroup") / key
                if path.exists():
                    sample[key] = int(path.read_text())
            sample.update(process_tree_memory())
            try:
                result = subprocess.run(["nvidia-smi", "--query-gpu=utilization.gpu,utilization.memory,memory.used,power.draw",
                    "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=3, check=True)
                sample["gpu_util_percent"], sample["memory_util_percent"], sample["gpu_used_MiB"], sample["power_W"] = [
                    float(v.strip()) for v in result.stdout.strip().splitlines()[0].split(",")]
            except (OSError, ValueError, subprocess.SubprocessError) as exc:
                sample["gpu_probe_error"] = type(exc).__name__
            telemetry.append(sample)
            stop.wait(5)

    torch.cuda.reset_peak_memory_stats()
    monitor_thread = threading.Thread(target=monitor, daemon=True)
    monitor_thread.start()
    profiler = TrainerProfiler(trainer, torch)
    try:
        with profiler:
            trainer.main.__wrapped__(cfg)
    finally:
        stop.set()
        monitor_thread.join(timeout=4)
        atomic_json(args.output / "batch_timings.json", {"records": profiler.records, "blocks": profiler.blocks})
        atomic_json(args.output / "telemetry.json", {"samples": telemetry,
                    "host_memory_scope": "Sampled profiler process tree PSS; shared pages apportioned by Linux. Excludes Modal service processes and unresident file cache; not a container peak or hard bound.",
                    "cuda_peak_allocated_bytes": torch.cuda.max_memory_allocated(),
                    "cuda_peak_reserved_bytes": torch.cuda.max_memory_reserved()})
        atomic_json(args.output / "checkpoint_timings.json", {"saves": profiler.saves})
    elapsed = time.perf_counter() - started
    summary = summarize_batches(profiler.records)
    atomic_json(args.output / "profile.json", {"status": "passed", "synthetic": False, "created_at": utc_now(),
        "run_id": args.run_id, "scope": "Synchronized CUDA throughput profile; not full baseline training",
        "elapsed_seconds": elapsed, "loaders": profiler.loaders, "batches": summary,
        "gpu": torch.cuda.get_device_name(0), "torch": torch.__version__, "cuda": torch.version.cuda,
        "checkpoint_dir": str(run_dir), "configuration_changes": overrides,
        "upstream_trainer_sha256": file_sha256(ROOT / "scripts/train_lewam.py"),
        "timing_note": "Compute includes forward/backward/clip/optimizer. Total adds measured next(loader) wait. CUDA synchronization adds diagnostic overhead; loader startup and file saves are reported separately."})
    print(json.dumps({"status": "passed", "elapsed_seconds": elapsed, "steady_training_updates":
                     summary["train"]["total_seconds"]["count"]}))


if __name__ == "__main__":
    main()
