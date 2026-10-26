import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
RUN_ID = "rss-mechanism-finish-20261026-v3"


def test_v3_approval_is_consumed_and_diagnostic_only():
    approval = json.loads((ROOT / "experiments/rich_supervision/RSS_MECHANISM_FINISH_V3_APPROVAL.json").read_text())
    result = json.loads((ROOT / "experiments/rich_supervision/evidence/modal" / RUN_ID / "call_result.json").read_text())
    assert approval["run_id"] == RUN_ID and approval["status"] == "consumed"
    assert approval["consumed_call_id"] == "fc-01M5WHC2B1T895W676VZWAKTW8"
    assert result["status"] == "remote_error_no_retry"
    assert approval["user_explicitly_approved"] is True and approval["budget_usd"] == 5
    assert approval["requested_resource_estimate_usd"] <= approval["budget_usd"]
    assert approval["native_preflight_required"] is True and approval["retries"] == 0
    assert approval["new_policy_fits"] == approval["policy_optimizer_updates"] == 0
    assert approval["simulator_actions"] == approval["new_rollouts"] == 0
    assert approval["pilot_authorized"] is False and approval["pilot_regardless_of_readout_gate"] is False
    launcher = (ROOT / "modal_rss_mechanism_finish_v3.py").read_text()
    detached_guard = launcher.index("require_detached_modal_run(sys.argv[1:])")
    approval_check = launcher.index("validate_approval(approval)", detached_guard)
    assert detached_guard < approval_check < launcher.index("complete.spawn(provenance)")


def test_v3_launcher_and_readback_keep_diagnostic_safeguards():
    launcher = (ROOT / "modal_rss_mechanism_finish_v3.py").read_text()
    readback = (ROOT / "scripts/rich/readback_rss_mechanism_finish_v3.py").read_text()
    assert RUN_ID in launcher and RUN_ID in readback
    assert "retries=0" in launcher and 'complete.spawn(provenance)' in launcher
    assert '"--preflight"' in launcher and 'claim_submission(ledger, "finish-v3"' in launcher
    assert ".spawn(" not in readback and "stop_owned_apps([owner[\"app_id\"]])" in readback
    assert "artifacts/rss_mechanism_finish_v3" in readback
    assert "except modal.exception.NotFoundError" in readback
    assert "if receipts:" in readback
