"""Repeatable preflight with explicit evidence for incomplete runtime gates."""

from __future__ import annotations

import json
import os
from pathlib import Path
import platform
import shutil
import subprocess
import sys
import urllib.error
import urllib.request

from .inspection import inspect_hdf5
from .provenance import atomic_json, file_sha256, utc_now, verify_source_snapshot


def run_command(command: list[str], *, cwd: Path, timeout: int = 30) -> dict:
    try:
        completed = subprocess.run(command, cwd=cwd, capture_output=True, text=True, timeout=timeout)
        return {"command": command, "returncode": completed.returncode,
                "stdout": completed.stdout[-16000:], "stderr": completed.stderr[-8000:]}
    except (OSError, subprocess.TimeoutExpired) as exc:
        return {"command": command, "returncode": None, "error": f"{type(exc).__name__}: {exc}"}


RUNTIME_PROBE = r'''
import importlib, importlib.metadata, importlib.util, json, sys
modules = {
    "torch": "torch", "torchvision": "torchvision", "numpy": "numpy",
    "h5py": "h5py", "hdf5plugin": "hdf5plugin", "hydra": "hydra-core",
    "stable_worldmodel": "stable-worldmodel", "stable_pretraining": "stable-pretraining",
    "mujoco": "mujoco", "dm_control": "dm-control", "robosuite": "robosuite",
    "robomimic": "robomimic", "pytest": "pytest"
}
result = {"python": sys.version, "executable": sys.executable, "packages": {}}
for module, distribution in modules.items():
    try:
        spec = importlib.util.find_spec(module)
        version = importlib.metadata.version(distribution) if spec is not None else None
        result["packages"][module] = {"available": spec is not None, "version": version}
    except (ImportError, ValueError, importlib.metadata.PackageNotFoundError) as exc:
        result["packages"][module] = {"available": False, "error": str(exc)}
try:
    import torch
    available = torch.cuda.is_available()
    result["torch"] = {"version": torch.__version__, "cuda_build": torch.version.cuda,
        "cuda_available": available, "device_count": torch.cuda.device_count()}
    if available:
        torch.ones(1, device="cuda").sum().item()
        result["torch"].update(cuda_allocation_passed=True, device_name=torch.cuda.get_device_name(0),
            vram_bytes=torch.cuda.get_device_properties(0).total_memory,
            cudnn_version=torch.backends.cudnn.version())
except Exception as exc:
    result["torch"] = {"error": f"{type(exc).__name__}: {exc}", "cuda_available": False}
for name in ["lewam.train.datasets", "lewam.models.lewam"]:
    try:
        importlib.import_module(name)
        result.setdefault("upstream_imports", {})[name] = {"passed": True}
    except Exception as exc:
        result.setdefault("upstream_imports", {})[name] = {"passed": False, "error": f"{type(exc).__name__}: {exc}"}
print(json.dumps(result))
'''


def probe_runtime(python: str | Path, repo_root: Path) -> dict:
    command = run_command([str(python), "-c", RUNTIME_PROBE], cwd=repo_root, timeout=60)
    result = {"command": command}
    if command.get("returncode") == 0:
        try:
            result["result"] = json.loads(command["stdout"].splitlines()[-1])
        except (ValueError, IndexError) as exc:
            result["error"] = f"Runtime did not return a JSON probe: {exc}"
    return result


def probe_hub_metadata() -> dict:
    """Fetch only public metadata; no tokens, weights, or paid inference."""
    endpoints = {
        "dataset": "https://huggingface.co/api/datasets/LeWAM/lewam-toolhang",
        "gr_checkpoint": "https://huggingface.co/api/models/LeWAM/lewam-toolhang",
        "teacher": "https://huggingface.co/api/models/google/embeddinggemma-2",
    }
    reports = {}
    for name, url in endpoints.items():
        try:
            request = urllib.request.Request(url, headers={"User-Agent": "lewam-rich-supervision-audit/1"})
            with urllib.request.urlopen(request, timeout=10) as handle:
                payload = handle.read(2_000_001)
            if len(payload) > 2_000_000:
                raise ValueError("Metadata response exceeds size limit")
            data = json.loads(payload)
            reports[name] = {"status": "passed", "url": url, "revision": data.get("sha"),
                "private": data.get("private"), "gated": data.get("gated"),
                "license": (data.get("cardData") or {}).get("license"),
                "files": [item.get("rfilename") for item in data.get("siblings", [])]}
        except (OSError, ValueError, urllib.error.URLError) as exc:
            reports[name] = {"status": "failed", "url": url, "error": f"{type(exc).__name__}: {exc}"}
    return reports


def collect_audit(repo_root: Path, config_path: Path, *, dataset: Path | None = None,
                  runtime_python: str | Path = sys.executable,
                  cuda_probe_python: str | Path | None = None,
                  probe_network: bool = False, probe_simulator: bool = False) -> dict:
    repo_root = repo_root.resolve()
    config = json.loads(config_path.read_text())
    snapshot_path = repo_root / config["upstream"]["snapshot_manifest"]
    source = verify_source_snapshot(repo_root, snapshot_path)
    if source["upstream_revision"] != config["upstream"]["revision"]:
        source["status"] = "failed"
        source["errors"].append("Configuration and source manifest revisions differ")
    disk = shutil.disk_usage(repo_root)
    report = {
        "schema_version": 1, "kind": "phase0_audit", "created_at": utc_now(),
        "synthetic": False, "status": "incomplete", "gate_G0_passed": False,
        "config_path": str(config_path.resolve()), "config_sha256": file_sha256(config_path),
        "repo_root": str(repo_root), "source": source,
        "host": {"platform": platform.platform(), "machine": platform.machine(),
                 "kernel": platform.release(), "python": sys.version,
                 "cpu_count": os.cpu_count(), "disk_total_bytes": disk.total,
                 "disk_free_bytes": disk.free,
                 "memory": run_command(["free", "-b"], cwd=repo_root),
                 "gpu_query": run_command(["nvidia-smi", "--query-gpu=name,memory.total,driver_version", "--format=csv,noheader"], cwd=repo_root)},
        "git": {"head": run_command(["git", "rev-parse", "HEAD"], cwd=repo_root),
                "branch": run_command(["git", "branch", "--show-current"], cwd=repo_root)},
        "implementation_files": {str(path.relative_to(repo_root)): file_sha256(path)
                                 for folder in ["lewam/rich_supervision", "scripts/rich"]
                                 for path in sorted((repo_root / folder).glob("*.py"))},
        "runtime": probe_runtime(runtime_python, repo_root),
        "checks": {}, "blockers": [],
    }
    if cuda_probe_python:
        report["supplemental_runtime"] = probe_runtime(cuda_probe_python, repo_root)
        report["supplemental_runtime"]["scope"] = "Read-only CUDA diagnostic in a different environment; does not establish canonical LeWAM readiness"
    report["hub"] = probe_hub_metadata() if probe_network else {"status": "not_run"}
    expected_dataset_hash = config.get("dataset", {}).get("sha256")
    report["dataset"] = inspect_hdf5(dataset, expected_sha256=expected_dataset_hash) if dataset else {"status": "not_run", "reason": "No benchmark HDF5 supplied"}
    report["simulator"] = run_command([str(runtime_python), "scripts/check_envs.py", "toolhang"], cwd=repo_root, timeout=60) if probe_simulator else {"status": "not_run"}
    runtime = report["runtime"].get("result", {})
    packages = runtime.get("packages", {})
    needed = ["torch", "torchvision", "numpy", "h5py", "hdf5plugin", "hydra", "stable_worldmodel", "stable_pretraining", "mujoco", "dm_control", "robosuite", "robomimic"]
    missing = [name for name in needed if not packages.get(name, {}).get("available")]
    pinned = {"stable_worldmodel": "0.1.1", "stable_pretraining": "0.1.7", "mujoco": "3.8.1", "dm_control": "1.0.41", "robosuite": "1.5.1"}
    mismatches = [f"{name}: expected {version}, found {packages.get(name, {}).get('version')}" for name, version in pinned.items()
                  if packages.get(name, {}).get("available") and packages[name].get("version") != version]
    imports = runtime.get("upstream_imports", {})
    dataset_ok = (bool(expected_dataset_hash) and bool(config.get("dataset", {}).get("revision"))
                  and report["dataset"].get("dataset_sha256") == expected_dataset_hash
                  and report["dataset"].get("status") == "passed"
                  and report["dataset"].get("provenance_complete")
                  and not report["dataset"].get("synthetic", True))
    hub = report["hub"]
    metadata_ok = all(hub.get(name, {}).get("status") == "passed" and hub[name].get("revision") and hub[name].get("license") for name in ["dataset", "gr_checkpoint", "teacher"])
    checks = {
        "pinned_source": (source["status"] == "passed", "Pinned source snapshot differs from the acquisition receipt"),
        "runtime_dependencies": (bool(runtime) and not missing and not mismatches,
                                 f"Missing packages: {missing}; version mismatches: {mismatches}"),
        "upstream_imports": (bool(imports) and all(item.get("passed") for item in imports.values()), "Upstream imports have not passed"),
        "cuda_allocation": (bool(runtime.get("torch", {}).get("cuda_allocation_passed")), "Canonical runtime cannot allocate CUDA tensors"),
        "benchmark_data": (bool(dataset_ok), "Real benchmark HDF5 needs a pinned release/hash and passing schema/decode/provenance checks"),
        "hub_revisions_and_licenses": (bool(metadata_ok), "Hub revisions/access/license metadata is incomplete; no source terms inferred"),
        "toolhang_simulator": (probe_simulator and report["simulator"].get("returncode") == 0, "Tool Hang simulator reset/render/step check has not passed"),
    }
    for name, (passed, reason) in checks.items():
        report["checks"][name] = {"passed": passed}
        if not passed:
            report["blockers"].append({"check": name, "reason": reason})
    report["gate_G0_passed"] = not report["blockers"]
    report["status"] = "passed" if report["gate_G0_passed"] else "incomplete"
    return report


def write_audit(output_dir: Path, report: dict) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    atomic_json(output_dir / "run_manifest.json", report)
    lines = ["# Environment and Phase 0 audit", "", f"Generated: {report['created_at']}", "",
             f"G0: **{'passed' if report['gate_G0_passed'] else 'incomplete'}**.", "",
             f"Upstream revision: `{report['source']['upstream_revision']}`.",
             f"Acquisition: {report['source'].get('scope')}", "",
             f"Free disk: {report['host']['disk_free_bytes'] / 1024**3:.1f} GiB.", "",
             "Machine-readable commands, errors, package versions, and dataset checks are in `run_manifest.json`.", "",
             "| Check | Passed |", "|---|---|"]
    lines.extend(f"| {name} | {check['passed']} |" for name, check in report["checks"].items())
    lines += ["", "## Outstanding prerequisites", ""]
    lines.extend(f"- {item['check']}: {item['reason']}" for item in report["blockers"])
    lines += ["", "No training or benchmark success result is implied by this audit.", ""]
    (output_dir / "environment_report.md").write_text("\n".join(lines))
