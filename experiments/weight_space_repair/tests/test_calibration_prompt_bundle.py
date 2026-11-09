import pytest
from weight_space_repair.calibration_prompt_bundle import audit_public


def test_private_identifier_rejected(tmp_path):
    (tmp_path/'prompt.txt').write_text('weight access /home/private/model.pt')
    with pytest.raises(ValueError,match='private identity'):
        audit_public(tmp_path,['/home/'])


def test_neutral_api_allowed(tmp_path):
    (tmp_path/'prompt.txt').write_text('load_original returns the audited copy')
    assert audit_public(tmp_path,['checkpoint_sha256','/home/'])
