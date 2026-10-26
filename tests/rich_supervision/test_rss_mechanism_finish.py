import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
RUN_ID = "rss-mechanism-finish-20261026-v1"


def test_final_diagnostic_approval_is_single_use_and_diagnostic_only():
    approval = json.loads((ROOT / "experiments/rich_supervision/RSS_MECHANISM_FINISH_APPROVAL.json").read_text())
    assert approval["run_id"] == RUN_ID and approval["status"] == "approved"
    assert approval["user_explicitly_approved"] is True and approval["budget_usd"] == 5
    assert approval["requested_resource_estimate_usd"] <= approval["budget_usd"]
    assert approval["native_preflight_required"] is True and approval["retries"] == 0
    assert approval["new_policy_fits"] == approval["policy_optimizer_updates"] == 0
    assert approval["simulator_actions"] == approval["new_rollouts"] == 0
    assert approval["pilot_authorized"] is False and approval["pilot_regardless_of_readout_gate"] is False


def test_final_diagnostic_launcher_and_readback_use_fresh_ids():
    launcher = (ROOT / "modal_rss_mechanism_finish.py").read_text()
    readback = (ROOT / "scripts/rich/readback_rss_mechanism_finish.py").read_text()
    assert RUN_ID in launcher and RUN_ID in readback
    assert "retries=0" in launcher and 'complete.spawn(provenance)' in launcher
    assert '"--preflight"' in launcher and 'claim_submission(ledger, "finish-v1"' in launcher
    assert ".spawn(" not in readback and "stop_owned_apps([owner[\"app_id\"]])" in readback
