"""Explicit identities for historical rich and newly trained rich checkpoints."""
import json
from pathlib import Path

from .checkpoints import sha256_file

ORIGINAL_SHA = "9a4b1e2971ef8009336af3e9787d6c013a34e847f8ad46ab6ccaa2ab228d32ae"
HISTORICAL_RICH_SHA = "2fa4eefcc8cc668808ee0e0b9f3c2c5b170bd0e48a0442a7da8429a0c3f57f2e"
NEW_LINEAGE = "paper2_new_fit_rich_s7_p5"


def validate_rich_lineage(contract):
    expected = contract["hashes"][contract["checkpoint"]]
    if contract["original_checkpoint_sha256"] != ORIGINAL_SHA:
        raise ValueError("wrong original checkpoint identity")
    if expected == HISTORICAL_RICH_SHA:
        return "Historical rich LeWAM D_s7_w5 pass5"
    identity = contract.get("checkpoint_identity", {})
    if identity.get("lineage") != NEW_LINEAGE:
        raise ValueError("new rich checkpoint identity needs explicit training lineage")
    receipt = contract.get("training_completion")
    if not receipt or receipt not in contract["hashes"] or sha256_file(receipt) != contract["hashes"][receipt]:
        raise ValueError("new rich training completion receipt missing or mismatched")
    data = json.loads(Path(receipt).read_text())
    if (data.get("status") != "complete" or data.get("identity") != NEW_LINEAGE
            or data.get("checkpoint_sha256") != expected or data.get("source_checkpoint_sha256") != ORIGINAL_SHA
            or data.get("passes") != 5 or data.get("historical_checkpoint_reproduced") is not False
            or data.get("native_reload_exact") is not True or data.get("bn_running_statistics_exact") is not True):
        raise ValueError("new rich training lineage is invalid or incomplete")
    return "New FIT-rich LeWAM s7 pass5"
