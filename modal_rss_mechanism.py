"""Single bounded L40S mechanism diagnostic; no retries, rollouts or optimizer updates."""
import json
import os
import subprocess
import sys
import time
os.environ["LEWAM_RUNTIME_MINIMAL"] = "1"
from modal_lewam import ROOT, REMOTE, STORAGE, image, volume
import modal
from lewam.rich_supervision.provenance import atomic_json, file_sha256, utc_now, verify_source_snapshot
from lewam.rich_supervision.remote_runtime import run_logged
from lewam.rich_supervision.cloud_queue import claim_submission
from lewam.rich_supervision.rss_mechanism import RUN_ID
from lewam.rich_supervision.rss_study import resource_bound

APPROVAL = ROOT / "experiments/rich_supervision/RSS_MECHANISM_APPROVAL.json"
app = modal.App("lewam-rss-mechanism-audit")
image = image.add_local_file(ROOT / "modal_lewam.py", "/root/modal_lewam.py")
image = image.add_local_file(ROOT / "experiments/rich_supervision/RSS_MECHANISM_RUN.md",
                             str(REMOTE / "experiments/rich_supervision/RSS_MECHANISM_RUN.md"))
RESOURCE_ESTIMATE = resource_bound(3600, gpu=True, cpu=8, memory=96, startup=600)


def validate_approval(approval):
    assert approval["run_id"] == RUN_ID and approval["status"] == "approved"
    assert approval["user_explicitly_approved"] is True and approval["budget_usd"] == 15.
    assert approval["diagnostic_reservation_usd"] >= RESOURCE_ESTIMATE
    assert approval["diagnostic"] == dict(saved_data_only=True, new_policy_updates=0,
        simulator_actions=0, new_rollouts=0, readout_probes_allowed=True,
        confirmation_or_test_for_selection=False)
    assert approval["rlm_changes_allowed"] is False


@app.function(image=image, gpu="L40S", cpu=(8, 8), memory=(98304, 98304),
              volumes={str(STORAGE): volume}, timeout=4200, startup_timeout=600,
              retries=0, max_containers=1, single_use_containers=True, scaledown_window=2)
def diagnose(provenance):
    validate_approval(provenance["approval"])
    out = STORAGE / "results/rich_supervision/modal" / RUN_ID
    if provenance.get("attempt"):
        out = out / provenance["attempt"]
    out.mkdir(parents=True, exist_ok=False)
    atomic_json(out / "invocation.json", dict(created_at=utc_now(), owner=modal.current_function_call_id(),
        provenance=provenance, requested_resource_estimate_usd=RESOURCE_ESTIMATE,
        hardware="L40S", cpu=8, memory_gib=96, execution_seconds=3600, startup_seconds=600))
    volume.commit()
    try:
        protected = verify_source_snapshot(REMOTE, REMOTE / "experiments/rich_supervision/evidence/phase0/upstream_snapshot.json")
        assert protected["status"] == "passed"
        for name, sha in provenance["sources"].items():
            if not name.startswith("modal_"):
                assert file_sha256(REMOTE / name) == sha, name
        atomic_json(out / "protected_source.json", protected)
        result = run_logged([sys.executable, "scripts/rich/diagnose_rss_mechanism.py", "--storage", str(STORAGE),
            "--output", str(out / "diagnostic"), "--commit"], root=REMOTE, output=out,
            name="diagnostic", timeout=3540, commit=volume.commit)
        assert result["status"] == "passed", result
        summary = json.loads((out / "diagnostic/summary.json").read_text())
        assert summary["status"] == "complete_mechanism_diagnostic"
        assert summary["policy_optimizer_updates"] == summary["simulator_actions"] == summary["new_rollouts"] == 0
        record = dict(status="diagnostic_complete_no_automatic_pilot", created_at=utc_now(),
            result_sha256=file_sha256(out / "diagnostic/summary.json"), gate=summary["gate"],
            new_policy_fits=0, new_rollouts=0, automatic_next_stage=False)
    except Exception as exc:
        record = dict(status="failed_no_retry", created_at=utc_now(), error=f"{type(exc).__name__}: {exc}",
            policy_optimizer_updates="Diagnostic contract is zero; inspect preserved progress after any infrastructure failure",
            new_rollouts=0, automatic_next_stage=False)
    atomic_json(out / "summary.json", record)
    volume.commit()
    return record


@app.local_entrypoint()
def main(resume_infrastructure: bool = False, code_repair: bool = False):
    approval = json.loads(APPROVAL.read_text())
    validate_approval(approval)
    assert not (resume_infrastructure and code_repair)
    if resume_infrastructure:
        retry = json.loads((ROOT / "experiments/rich_supervision/RSS_MECHANISM_RETRY_APPROVAL.json").read_text())
        assert retry["status"] == "approved" and retry["user_explicitly_approved"] is True
        assert retry["original_call_id"] == "fc-01M5T6V7EE0AKASE9PGNP63KBP"
        assert retry["original_task_id"] == "" and retry["additional_budget_usd"] == 0.
    if code_repair:
        repair = json.loads((ROOT / "experiments/rich_supervision/RSS_MECHANISM_REPAIR_APPROVAL.json").read_text())
        assert repair["status"] == "approved" and repair["user_explicitly_approved"] is True
        assert repair["prior_call_id"] == "fc-01M5T73KEC7VFC73GTVEK9RBBH"
        assert repair["additional_budget_usd"] == 0. and repair["further_retries_allowed"] is False
    names = ["modal_rss_mechanism.py", "scripts/rich/diagnose_rss_mechanism.py",
        "scripts/rich/analyze_rss_divergence.py", "lewam/rich_supervision/rss_mechanism.py",
        "lewam/rich_supervision/rss_metrics.py", "lewam/rich_supervision/rss_training.py",
        "lewam/rich_supervision/rss_fitting.py", "lewam/rich_supervision/rss_study.py",
        "lewam/rich_supervision/square_training.py", "lewam/rich_supervision/square_runtime.py",
        "lewam/rich_supervision/square_corrections.py", "lewam/rich_supervision/square.py",
        "lewam/rich_supervision/datasets.py", "lewam/rich_supervision/transforms.py",
        "lewam/rich_supervision/reproducibility.py", "lewam/rich_supervision/provenance.py",
        "lewam/rich_supervision/remote_runtime.py", "lewam/rich_supervision/cloud_queue.py",
        "experiments/rich_supervision/RSS_MECHANISM_RUN.md", str(APPROVAL.relative_to(ROOT))]
    head = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    assert not subprocess.check_output(["git", "status", "--porcelain", "--", *names], cwd=ROOT, text=True).strip()
    assert subprocess.check_output(["git", "ls-remote", "origin", "refs/heads/main"], cwd=ROOT, text=True).split()[0] == head
    provenance = dict(git_head=head, sources={name: file_sha256(ROOT / name) for name in names},
        approval=approval, requested_resource_estimate_usd=RESOURCE_ESTIMATE,
        hardware=dict(gpu="L40S", cpu=8, memory_gib=96, execution_seconds=3600, startup_seconds=600),
        attempt="repair-v3" if code_repair else None)
    provenance["sources"].pop(str(APPROVAL.relative_to(ROOT)))
    ledger = modal.Dict.from_name("lewam-" + RUN_ID, create_if_missing=True)
    key = "diagnostic-code-repair-v3" if code_repair else "diagnostic-infrastructure-v2" if resume_infrastructure else "diagnostic-v1"
    claim = claim_submission(ledger, key, lambda: diagnose.spawn(provenance), time.time, 4200)
    evidence = ROOT / "experiments/rich_supervision/evidence/modal" / RUN_ID
    receipt = "call_diagnostic_v3.json" if code_repair else "call_diagnostic_v2.json" if resume_infrastructure else "call_diagnostic_v1.json"
    atomic_json(evidence / receipt, dict(app_id=app.app_id, call_id=claim["call_id"],
        created_at=utc_now(), infrastructure_resubmission=resume_infrastructure, code_repair=code_repair, **provenance))
    print(json.dumps(dict(app_id=app.app_id, call_id=claim["call_id"], git_head=head,
        requested_resource_estimate_usd=RESOURCE_ESTIMATE)), flush=True)
