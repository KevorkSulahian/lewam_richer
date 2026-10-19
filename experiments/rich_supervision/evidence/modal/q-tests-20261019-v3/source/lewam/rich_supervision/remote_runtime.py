"""Persistent benchmark acquisition and bounded runtime checks for Modal.

This module imports no Modal SDK. It can be tested locally and executed in the
remote Python 3.11 image. Account credentials never enter these helpers.
"""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import time

from .provenance import atomic_json, file_sha256, utc_now


DATASET_ID = "LeWAM/lewam-toolhang"
UPSTREAM_SHA = "f57659fb26858082975794d37a8f3d380ddc1fa7"
ROBOMIMIC_SHA = "9ce065180dbcc38ddf8fa4218daa2e75b5fdc28a"
DEXMIMICGEN_SHA = "940e8a1b3ad70eb1925ada6b364b197de6bb2af9"


def validate_run_id(run_id: str) -> str:
    if not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_-]{0,79}", run_id):
        raise ValueError("Run ID must contain 1–80 safe alphanumeric, underscore, or hyphen characters")
    return run_id


def _field(value, name, default=None):
    return value.get(name, default) if isinstance(value, dict) else getattr(value, name, default)


def acquire_toolhang(storage: Path, *, api=None, downloader=None) -> dict:
    """Resolve the release, download its HDF5, and verify public LFS integrity."""
    if api is None or downloader is None:
        from huggingface_hub import HfApi, hf_hub_download
        api = api or HfApi(token=False)
        downloader = downloader or hf_hub_download
    info = api.dataset_info(DATASET_ID, files_metadata=True)
    revision = _field(info, "sha")
    if not isinstance(revision, str) or not re.fullmatch(r"[0-9a-f]{40}", revision):
        raise ValueError("Hub did not return an immutable dataset revision")
    files = [f for f in _field(info, "siblings", []) if _field(f, "rfilename") == "toolhang.h5"]
    if len(files) != 1:
        raise ValueError("Expected exactly one toolhang.h5 in the pinned release")
    record = files[0]
    lfs = _field(record, "lfs")
    expected_hash = _field(lfs, "sha256")
    expected_size = _field(record, "size") or _field(lfs, "size")
    if not isinstance(expected_hash, str) or not re.fullmatch(r"[0-9a-f]{64}", expected_hash):
        raise ValueError("Public dataset metadata has no full-file LFS SHA-256")
    directory = storage / "datasets"
    directory.mkdir(parents=True, exist_ok=True)
    downloaded = Path(downloader(repo_id=DATASET_ID, filename="toolhang.h5", repo_type="dataset",
        revision=revision, local_dir=str(directory), token=False)).resolve()
    if downloaded != (directory / "toolhang.h5").resolve():
        raise ValueError("Downloader returned a path outside the requested benchmark location")
    actual_hash = file_sha256(downloaded)
    if actual_hash != expected_hash or (expected_size is not None and downloaded.stat().st_size != expected_size):
        raise ValueError("Downloaded benchmark differs from its pinned Hub LFS metadata")
    card = _field(info, "card_data") or _field(info, "cardData") or {}
    license_value = _field(card, "license")
    receipt = {"schema_version": 1, "created_at": utc_now(), "kind": "benchmark_acquisition",
        "synthetic": False, "status": "passed", "repo_id": DATASET_ID, "revision": revision,
        "path": str(downloaded), "sha256": actual_hash, "expected_lfs_sha256": expected_hash,
        "bytes": downloaded.stat().st_size, "license": license_value,
        "license_status": "declared_in_dataset_card" if license_value else "not_declared_in_returned_metadata",
        "source_url": f"https://huggingface.co/datasets/{DATASET_ID}/tree/{revision}"}
    atomic_json(directory / "toolhang_source_manifest.json", receipt)
    return receipt


def training_smoke_command(storage: Path, run_id: str, *, python: str = sys.executable) -> list[str]:
    validate_run_id(run_id)
    return [python, "scripts/train_lewam.py", "--config-name", "tc",
        f"dataset_path={storage / 'datasets/toolhang.h5'}", f"run_name=smoke_tc_{run_id}", "seed=42",
        "data.source=decomp", "data.load_in_ram=false", "data.num_workers=4", "data.prefetch_factor=2",
        "train.batch_size=64", "train.epochs=2", "train.warmup_epochs=1", "train.steps_per_epoch=8",
        "train.precision=fp32", "resume=false"]


def evaluation_smoke_command(run_id: str, *, python: str = sys.executable) -> list[str]:
    validate_run_id(run_id)
    return [python, "scripts/eval_lewam.py", "--config-name", "toolhang",
        f"policy=smoke_tc_{run_id}", "seed=42", "eval.num_eval=2",
        "eval.mode=lewam_policy", "eval.full_traj=true", "eval.task_only=true"]


def training_profile_command(storage: Path, run_id: str, output: Path, *, python: str = sys.executable) -> list[str]:
    validate_run_id(run_id)
    return [python, "scripts/rich/profile_baseline.py", "--storage", str(storage),
            "--run-id", run_id, "--output", str(output), "--steps-per-epoch", "128"]


def run_logged(command: list[str], *, root: Path, output: Path, name: str,
               timeout: int, commit=None) -> dict:
    """Persist stdout and an exit receipt, committing progress while work runs."""
    output.mkdir(parents=True, exist_ok=True)
    logfile = output / f"{name}.log"
    started = time.monotonic()
    result = {"command": command, "started_at": utc_now(), "log": str(logfile)}
    child_env = {**os.environ, "PYTHONUNBUFFERED": "1"}
    process = None
    try:
        with logfile.open("w") as handle:
            process = subprocess.Popen(command, cwd=root, env=child_env, stdout=handle, stderr=subprocess.STDOUT)
            last_commit = time.monotonic()
            while process.poll() is None:
                if time.monotonic() - started > timeout:
                    process.terminate()
                    try:
                        process.wait(timeout=10)
                    except subprocess.TimeoutExpired:
                        process.kill()
                        process.wait()
                    result["timed_out"] = True
                    break
                if commit and time.monotonic() - last_commit >= 30:
                    commit()
                    last_commit = time.monotonic()
                time.sleep(0.5)
            result["returncode"] = process.wait()
    except OSError as exc:
        result.update(returncode=None, error=f"{type(exc).__name__}: {exc}")
    finally:
        if process is not None and process.poll() is None:
            process.kill()
            process.wait()
        result["elapsed_seconds"] = time.monotonic() - started
        result["status"] = "passed" if result.get("returncode") == 0 and not result.get("timed_out") else "failed"
        if logfile.exists():
            result["output_tail"] = logfile.read_bytes()[-6000:].decode(errors="replace")
        atomic_json(output / f"{name}_command.json", result)
        if commit:
            commit()
    return result


def decode_frames(root: Path, storage: Path, acquisition: dict, *, output: Path, commit=None) -> dict:
    target = storage / "decomp/toolhang/pixels.npy"
    manifest_path = storage / "decomp/toolhang/source_fingerprint.json"
    if target.is_file() and manifest_path.is_file():
        saved = json.loads(manifest_path.read_text())
        if saved.get("source_sha256") == acquisition["sha256"] and saved.get("decoded_sha256") == file_sha256(target):
            return {"status": "passed", "reused": True, "path": str(target), **saved}
        raise ValueError("Existing decompressed frames have a different or unverifiable source; use fresh storage")
    result = run_logged([sys.executable, "scripts/decompress_h5.py", "--dataset_path", acquisition["path"],
        "--decomp_dir", str(storage / "decomp"), "--views", "pixels"], root=root, output=output,
        name="decompress", timeout=1200, commit=commit)
    if result["status"] != "passed":
        return result
    receipt = {"source_sha256": acquisition["sha256"], "dataset_revision": acquisition["revision"],
               "views": ["pixels"], "decoded_sha256": file_sha256(target), "decoded_bytes": target.stat().st_size}
    atomic_json(manifest_path, receipt)
    if commit:
        commit()
    return {"status": "passed", "reused": False, "path": str(target), **receipt}


def evidence_bundle(output: Path, *, max_bytes: int = 32 * 1024 * 1024) -> bytes:
    """Return receipts/logs, keeping data, models, and videos on the Volume."""
    import io
    import tarfile
    buffer = io.BytesIO()
    total = 0
    with tarfile.open(fileobj=buffer, mode="w:gz") as archive:
        for path in sorted(output.rglob("*")):
            if not path.is_file() or path.is_symlink() or path.suffix not in {".json", ".md", ".txt", ".log", ".xml", ".yaml"}:
                continue
            total += path.stat().st_size
            if total > max_bytes:
                raise ValueError("Evidence bundle exceeds size limit; retrieve logs from the Volume")
            archive.add(path, arcname=str(path.relative_to(output)), recursive=False)
    return buffer.getvalue()


def extract_evidence(payload: bytes, destination: Path) -> None:
    import io
    import tarfile
    destination.mkdir(parents=True, exist_ok=True)
    with tarfile.open(fileobj=io.BytesIO(payload), mode="r:gz") as archive:
        members = archive.getmembers()
        if sum(member.size for member in members) > 32 * 1024 * 1024:
            raise ValueError("Remote evidence exceeds the allowed unpacked size")
        for member in members:
            target = destination / member.name
            if not member.isfile() or not target.resolve().is_relative_to(destination.resolve()):
                raise ValueError("Unsafe remote evidence archive")
        for member in members:
            target = destination / member.name
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(archive.extractfile(member).read())
