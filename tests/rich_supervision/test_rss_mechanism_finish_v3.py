import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
RUN_ID = "rss-mechanism-finish-20261026-v3"


def test_v3_submission_is_blocked_until_budget_approval():
    approval = json.loads((ROOT / "experiments/rich_supervision/RSS_MECHANISM_FINISH_V3_APPROVAL.json").read_text())
    assert approval["run_id"] == RUN_ID and approval["status"] == "pending_budget_cap"
    assert approval["user_explicitly_approved"] is False and approval["budget_usd"] is None
    assert approval["requested_resource_estimate_usd"] == 3.611664
    launcher = (ROOT / "modal_rss_mechanism_finish_v3.py").read_text()
    assert launcher.index("validate_approval(approval)") < launcher.index("complete.spawn(provenance)")


def test_v3_launcher_and_readback_keep_diagnostic_safeguards():
    launcher = (ROOT / "modal_rss_mechanism_finish_v3.py").read_text()
    readback = (ROOT / "scripts/rich/readback_rss_mechanism_finish_v3.py").read_text()
    assert RUN_ID in launcher and RUN_ID in readback
    assert "retries=0" in launcher and 'complete.spawn(provenance)' in launcher
    assert '"--preflight"' in launcher and 'claim_submission(ledger, "finish-v3"' in launcher
    assert ".spawn(" not in readback and "stop_owned_apps([owner[\"app_id\"]])" in readback
    assert "artifacts/rss_mechanism_finish_v3" in readback
