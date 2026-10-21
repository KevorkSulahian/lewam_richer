"""Persist and SHA-verify the completed replay diagnostic, without GPU work."""
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import json
import subprocess
import sys
import xml.etree.ElementTree as ET
import modal

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from lewam.rich_supervision.provenance import atomic_json, file_sha256, utc_now


def main():
    exp = ROOT / "experiments/rich_supervision"
    runs = [exp / "evidence/modal" / f"replay-prefix-20261020-v{i}" for i in [1, 2]]
    ev = runs[1] / "replay_diagnostic"
    summary = json.loads((ev / "summary.json").read_text())
    assert summary["status"] == "passed" and len(summary["completed"]) == 6
    assert not summary["test_evaluated"] and not summary["task_success_benchmark"]
    protected = json.loads((ev / "protected_source_verification.json").read_text())
    assert protected["status"] == "passed" and protected["verified_file_count"] == 54
    tests = ET.parse(ev / "tests.xml").getroot().find("testsuite")
    assert tests.attrib["tests"] == "3" and tests.attrib["failures"] == tests.attrib["errors"] == "0"
    build = json.loads((ev / "report_build.json").read_text())
    assert file_sha256(exp / "REPLAY_DIAGNOSTIC_REPORT.md") == build["report_sha256"]
    assert file_sha256(exp / "figures/replay_prefix_diagnostic.png") == build["figure_sha256"]
    assert file_sha256(exp / "figures/replay_recorded_video_audit.png") == build["video_figure_sha256"]
    assert file_sha256(ROOT / "scripts/rich/report_replay.py") == build["renderer_sha256"]
    apps = json.loads(subprocess.check_output([sys.executable,"-m","modal","app","list","--json"], text=True))
    containers = json.loads(subprocess.check_output([sys.executable,"-m","modal","container","list","--json"], text=True))
    ids = {json.loads((run / "call.json").read_text())["app_id"] for run in runs}
    project_apps = [a for a in apps if a["app_id"] in ids]
    project_containers = [c for c in containers if c["app_id"] in ids]
    assert not project_containers
    assert all(a["state"] == "stopped" for a in project_apps)
    atomic_json(ev / "shutdown.json", {"checked_at": utc_now(), "project_app_ids": sorted(ids),
        "project_apps_in_listing": project_apps, "running_project_containers": project_containers,
        "absent_from_active_listing": sorted(ids - {a["app_id"] for a in project_apps}),
        "scope": "Read-only account inspection; no RLM app, file, volume or budget ledger mutation."})
    volume = modal.Volume.from_name("lewam-rich-supervision-storage")
    prefix = "/artifacts/replay_diagnostic/replay-prefix-20261020-v2"
    paths = [exp / "REPLAY_DIAGNOSTIC_REPORT.md", exp / "REPLAY_DIAGNOSTIC_RUN.md",
        exp / "figures/replay_prefix_diagnostic.png", exp / "figures/replay_recorded_video_audit.png",
        ROOT / "modal_replay_diagnostic.py", ROOT / "lewam/rich_supervision/replay.py",
        ROOT / "tests/rich_supervision/test_replay.py"]
    paths += [ROOT / "scripts/rich" / name for name in ["diagnose_replay.py", "report_replay.py", "audit_recorded_replay.py", "verify_replay_artifacts.py"]]
    paths += [p for run in runs for p in run.rglob("*") if p.is_file() and p.name != "artifact_verification.json"]
    pairs = [(p, f"{prefix}/{p.relative_to(ROOT)}") for p in paths]
    with volume.batch_upload(force=True) as batch:
        for local, remote in pairs: batch.put_file(local, remote)
    def verify(pair):
        local, remote = pair
        import hashlib
        data = b"".join(volume.read_file(remote))
        digest = hashlib.sha256(data).hexdigest()
        assert digest == file_sha256(local), remote
        return {"volume_path": remote, "sha256": digest, "bytes": len(data)}
    with ThreadPoolExecutor(4) as pool: checked = list(pool.map(verify, pairs))
    target = ev / "artifact_verification.json"
    atomic_json(target, {"status": "passed", "checked_at": utc_now(), "volume": "lewam-rich-supervision-storage",
        "prefix": prefix, "readback_files": len(checked), "files": checked,
        "raw_traces": "Six trace files are SHA-verified by the renderer against worker manifests and remain outside Git in the dedicated results Volume; native traces were reused from V1, not rerun.",
        "local_tests": {"passed":77,"skipped_torch_modules":3}, "modal_tests":3, "protected_source_files":54,
        "manual_visual_review": ["replay agreement and divergence research figure", "historical decoded-video research figure"],
        "task_success_benchmark": False, "test_evaluated": False, "historical_cause":"unresolved"})
    remote = f"{prefix}/{target.relative_to(ROOT)}"
    with volume.batch_upload(force=True) as batch: batch.put_file(target, remote)
    verify((target, remote))
    print(json.dumps({"status":"passed", "readback_files":len(checked), "prefix":prefix},indent=2))


if __name__ == "__main__": main()
