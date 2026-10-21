"""Persist the completed staged-study report and verify its viewer by SHA-256.

Run with the project's existing Modal SDK environment; no training or evaluation.
Bulky checkpoints and videos remain on the dedicated project Volume.
"""
from __future__ import annotations

import hashlib
import json
import shutil
import subprocess
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path

import modal

ROOT = Path(__file__).resolve().parents[2]
RUN = "staged-dense-seed7-20261020-v1"
EXP = ROOT / "experiments/rich_supervision"
EVIDENCE = EXP / "evidence/modal" / RUN
VIEWER = ROOT.parent / "artifacts/staged_inference"
VOLUME = "lewam-rich-supervision-storage"
VIEWER_REMOTE = f"/artifacts/staged_inference/{RUN}"
REPORT_REMOTE = f"/artifacts/staged_reports/{RUN}"
APP = "ap-hLb6u7yL1P8pfQ6jGXA6GV"


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(path: Path):
    return json.loads(path.read_text())


def save(path: Path, data) -> None:
    path.write_text(json.dumps(data, indent=2, sort_keys=True) + "\n")


def main() -> None:
    now = datetime.now(timezone.utc).isoformat()
    build = read(EVIDENCE / "staged_report_build.json")
    summary = read(EVIDENCE / "staged_comparison/summary.json")
    training = read(EVIDENCE / "staged_comparison/training_milestone_validation.json")
    audit = read(EVIDENCE / "staged_comparison/reference_replay_audit.json")
    qa = read(VIEWER / "browser_validation.json")
    assert qa["status"] == "passed" and qa["mode"] == "fixed_final_epoch_5"
    shutil.copyfile(VIEWER / "browser_validation.json", EVIDENCE / "browser_validation.json")
    assert build["successes"] == [13, 11, 12]
    assert [e["successes"] for e in summary["evaluations"]] == build["successes"]
    assert build["unique_starts"] == 20 and build["video_count"] == 60
    assert not summary["test_evaluated"] and summary["pretraining_evaluation_overlap"]
    assert training["gradient_updates_verified"] == 1024
    assert all(x <= 0.1 + 1e-12 for x in training["maximum_ratios_recomputed"].values())
    outcomes = summary["training"]["outcomes"]
    assert [o["policy_updates"] for o in outcomes] == [0, 1280, 1024]
    assert all(o["head_updates"] == 1280 for o in outcomes)
    assert all(o["strict_native_reload"] == "passed" for o in outcomes)
    assert all(not o["forbidden_parameter_or_buffer_changes"] for o in outcomes)
    assert len({o["initial_policy_state_sha256"] for o in outcomes}) == 1
    assert len({o["initial_head_state_sha256"] for o in outcomes}) == 1
    for epoch in range(5):
        for key in ["data_crop_trace_sha256", "dense_label_trace_sha256"]:
            assert len({o["history"][epoch][key] for o in outcomes}) == 1
    assert audit["checkpoint_bytes_equal"] and audit["previous_successes"] == 16
    assert audit["current_successes"] == 13
    assert sha(EXP / "STAGED_FINE_TUNING_REPORT.md") == build["report_sha256"]
    assert sha(ROOT / "scripts/rich/report_staged.py") == build["renderer_sha256"]
    assert sha(EVIDENCE / "staged_comparison/reference_replay_audit.json") == build["reference_replay_audit_sha256"]
    for name, metadata in build["figures"].items():
        assert sha(EXP / "figures" / name) == metadata["sha256"]
    for name, expected in build["viewer_hashes"].items():
        assert sha(VIEWER / name) == expected
    save(EVIDENCE / "milestone_validation.json", {
        "status": "passed_with_disclosed_evaluation_replay_limitation", "checked_at": now,
        "successes_frozen_ordinary_staged": build["successes"], "unique_starts": 20,
        "native_recordings": 60, "fixed_final_epoch": 5, "test_evaluated": False,
        "pretraining_evaluation_overlap": True, "task_gain_over_frozen": False,
        "matched_initial_policy_head_and_sample_traces": True,
        "policy_updates": [0, 1280, 1024], "head_updates_per_condition": 1280,
        "labeled_presentations_per_condition": 40960,
        "strict_native_reload": [o["strict_native_reload"] for o in outcomes],
        "policy_file_sha256": {o["arm"]: o["final_policy_file_sha256"] for o in outcomes},
        "gradient_updates_verified": 1024, "maximum_gradient_ratios": training["maximum_ratios_recomputed"],
        "forbidden_parameter_or_buffer_changes": [], "reference_replay_cause": "unresolved",
        "previous_reference_successes": 16, "current_reference_successes": 13,
        "canonical_modal_torch_tests": {"passed": 12, "receipt": "staged_comparison/tests.xml"},
        "local_tests_prior_milestone": {"passed": 74, "torch_modules_skipped": 3},
        "browser_validation": "browser_validation.json", "browser_qa_script_sha256": sha(ROOT / "scripts/rich/verify_staged_viewer.mjs"),
        "manual_visual_review": ["result and box-prediction figures", "two GIF contact sheets", "desktop and mobile viewer screenshots"],
        "report_sha256": build["report_sha256"], "renderer_sha256": build["renderer_sha256"],
    })
    # Only inspect account status; never stop unrelated apps or mutate RLM resources.
    import sys
    def modal_json(*args):
        return json.loads(subprocess.check_output([sys.executable, "-m", "modal", *args, "--json"], text=True))
    apps = modal_json("app", "list")
    containers = modal_json("container", "list")
    active = [a for a in apps if a["app_id"] == APP and a["state"] not in {"stopped"}]
    assert not active, active
    assert not containers, containers
    save(EVIDENCE / "shutdown.json", {
        "checked_at": now, "app_id": APP, "active_project_apps": active,
        "running_account_containers": containers,
        "app_not_in_active_listing": not any(a["app_id"] == APP for a in apps),
        "scope": "Read-only status inspection; unrelated apps and RLM files/volumes/budget ledgers untouched.",
    })
    volume = modal.Volume.from_name(VOLUME)
    pairs = []
    for name in ["index.html", "data.js", "data.json", "manifest.json"]:
        pairs.append((VIEWER / name, f"{VIEWER_REMOTE}/{name}"))
    for key, metadata in build["videos"].items():
        arm, index = key.split("/")
        path = VIEWER / "agent" / arm / f"env_{index}.mp4"
        assert sha(path) == metadata["agent_sha256"]
        pairs.append((path, f"{VIEWER_REMOTE}/agent/{arm}/env_{index}.mp4"))
    # Upload compact scientific artifacts and evidence, never local raw videos/checkpoints.
    reports = [EXP / "STAGED_FINE_TUNING_REPORT.md", EXP / "STAGED_FINE_TUNING_RUN.md"]
    reports += [EXP / "figures" / name for name in build["figures"]]
    reports += [ROOT / "scripts/rich" / name for name in ["report_staged.py", "staged_viewer.html", "verify_staged_viewer.mjs", "verify_staged_artifacts.py"]]
    reports += sorted(p for p in EVIDENCE.rglob("*") if p.is_file() and p.name != "artifact_verification.json")
    report_pairs = [(p, f"{REPORT_REMOTE}/{p.relative_to(ROOT)}") for p in reports]
    with volume.batch_upload(force=True) as batch:
        for path, remote in report_pairs:
            batch.put_file(path, remote)
        batch.put_file(EVIDENCE / "browser_validation.json", f"{VIEWER_REMOTE}/browser_validation.json")
    pairs += report_pairs
    def verify(pair):
        path, remote = pair
        digest = hashlib.sha256()
        size = 0
        for chunk in volume.read_file(remote):
            digest.update(chunk); size += len(chunk)
        assert digest.hexdigest() == sha(path), remote
        return {"volume_path": remote, "sha256": digest.hexdigest(), "bytes": size}
    with ThreadPoolExecutor(max_workers=4) as pool:
        verified = list(pool.map(verify, pairs))
    receipt = {
        "status": "passed", "checked_at": datetime.now(timezone.utc).isoformat(),
        "volume": VOLUME, "viewer_prefix": VIEWER_REMOTE, "report_prefix": REPORT_REMOTE,
        "verified_file_count": len(verified), "agent_video_count": 60,
        "files": verified,
        "checkpoint_scope": "Checkpoint files remain in dedicated Volume locations; their worker hashes and strict native reload receipts are preserved. This readback checks viewer, report and evidence files, not checkpoint bytes anew.",
        "native_video_scope": "All 60 original video hashes were verified during report rendering; this readback verifies the 60 derived agent-camera clips.",
    }
    save(EVIDENCE / "artifact_verification.json", receipt)
    remote = f"{REPORT_REMOTE}/{(EVIDENCE / 'artifact_verification.json').relative_to(ROOT)}"
    with volume.batch_upload(force=True) as batch:
        batch.put_file(EVIDENCE / "artifact_verification.json", remote)
    assert hashlib.sha256(b"".join(volume.read_file(remote))).hexdigest() == sha(EVIDENCE / "artifact_verification.json")
    print(json.dumps({"status": "passed", "readback_files": len(verified), "viewer": VIEWER_REMOTE, "report": REPORT_REMOTE}, indent=2))


if __name__ == "__main__":
    main()
