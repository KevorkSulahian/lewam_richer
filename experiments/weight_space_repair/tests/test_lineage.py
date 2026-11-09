import json

import pytest

from weight_space_repair.lineage import validate_rich_lineage, ORIGINAL_SHA, HISTORICAL_RICH_SHA, NEW_LINEAGE
from weight_space_repair.checkpoints import sha256_file


def test_historical_identity_and_new_training_receipt_are_distinct(tmp_path):
    contract=dict(checkpoint="model",hashes={"model":HISTORICAL_RICH_SHA},original_checkpoint_sha256=ORIGINAL_SHA)
    assert validate_rich_lineage(contract).startswith("Historical")
    contract['hashes']['model']='newsha'
    with pytest.raises(ValueError,match="explicit"):
        validate_rich_lineage(contract)
    receipt=tmp_path/'completion.json'
    data=dict(status="complete",identity=NEW_LINEAGE,checkpoint_sha256="newsha",source_checkpoint_sha256=ORIGINAL_SHA,
        passes=5,historical_checkpoint_reproduced=False,native_reload_exact=True,bn_running_statistics_exact=True)
    receipt.write_text(json.dumps(data))
    contract.update(checkpoint_identity=dict(lineage=NEW_LINEAGE),training_completion=str(receipt))
    contract['hashes'][str(receipt)]=sha256_file(receipt)
    assert validate_rich_lineage(contract).startswith("New FIT-rich")
    data['historical_checkpoint_reproduced']=True;receipt.write_text(json.dumps(data))
    contract['hashes'][str(receipt)]=sha256_file(receipt)
    with pytest.raises(ValueError,match="invalid"):
        validate_rich_lineage(contract)
