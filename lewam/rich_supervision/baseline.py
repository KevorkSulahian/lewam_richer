"""Exact upstream P commands and completion checks for a detached baseline."""

from __future__ import annotations

from pathlib import Path
import re
import sys

from .remote_runtime import validate_run_id

BASELINE_TIMEOUT = 20 * 3600
TRAIN_TIMEOUT = 18 * 3600
EVAL_TIMEOUT = 90 * 60


def run_name(run_id: str) -> str:
    return f"p_tc_{validate_run_id(run_id)}"


def training_command(storage: Path, run_id: str, *, python: str = sys.executable) -> list[str]:
    name = run_name(run_id)
    return [python, "scripts/train_lewam.py", "--config-name", "tc",
        f"dataset_path={storage / 'datasets/toolhang.h5'}", f"run_name={name}", "seed=42",
        f"run_dir=/tmp/lewam_p/{name}", f"ckpt_sync_dir={storage / 'checkpoints' / name}",
        "data.source=decomp", "data.load_in_ram=false", "data.num_workers=4", "data.prefetch_factor=2",
        "train.epochs=120", "train.warmup_epochs=10", "train.batch_size=64", "train.precision=fp32",
        "train.steps_per_epoch=0", "resume=false"]


def evaluation_command(run_id: str, *, python: str = sys.executable) -> list[str]:
    return [python, "scripts/eval_lewam.py", "--config-name", "toolhang", f"policy={run_name(run_id)}",
        "seed=42", "eval.num_eval=50", "eval.mode=lewam_policy", "eval.full_traj=true", "eval.task_only=true"]


def training_progress(text: str) -> dict:
    if re.search(r"\b(?:act|state|reg|zstd)=[+-]?(?:nan|inf)\b", text, flags=re.IGNORECASE):
        raise ValueError("Nonfinite training or validation loss in the upstream log")
    if "COLLAPSE_KILL" in text:
        raise ValueError("Upstream collapse guard stopped the baseline early")
    epochs = re.findall(r"\[lewam\] ep (\d+)/120\s+.*?\s+(\d+(?:\.\d+)?)s", text)
    return {"training_loop_entered": "[lewam] precision=fp32" in text,
            "last_epoch_logged": int(epochs[-1][0]) if epochs else 0,
            "last_epoch_seconds": float(epochs[-1][1]) if epochs else None,
            "trainer_reported_done": "[lewam] DONE" in text}


def require_complete(progress: dict, *, checkpoint_epoch: int, collapse_marker: bool) -> None:
    if collapse_marker or checkpoint_epoch != 119 or progress["last_epoch_logged"] != 120 or not progress["trainer_reported_done"]:
        raise ValueError("Full 120-epoch baseline is incomplete; do not evaluate it as a completed reference")
