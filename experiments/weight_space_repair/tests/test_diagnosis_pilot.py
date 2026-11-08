import pytest

from weight_space_repair.diagnosis_pilot import validate_reply


def test_abstention_and_citation_validation():
    observation = dict(case_index=1, trajectory_slot=0, step=2)
    reply = dict(schema_version=1, network_label="X", assessment="Insufficient causal evidence",
                 edit_justified=False, edit_assessment="No justified coordinates",
                 hypotheses=[], additional_evidence_needed="Intervention controls")
    assert validate_reply(reply, "X", [observation]) == reply
    reply["hypotheses"] = [dict(component="blocks.0.qkv_action", claim="Sensitivity",
        evidence_refs=[observation], predicted_zero_minus_random_failure_contrast="uncertain",
        distinguishing_test="Random replacement", limitations="Prediction only")]
    assert validate_reply(reply, "X", [observation]) == reply
    with pytest.raises(ValueError, match="unknown observation"):
        validate_reply(reply, "X", [])
    with pytest.raises(ValueError, match="label"):
        validate_reply(reply, "Y", [observation])
    reply["hypotheses"] *= 2
    with pytest.raises(ValueError, match="repeated"):
        validate_reply(reply, "X", [observation])
