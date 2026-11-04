import pytest

from weight_space_repair.proposals import EditBudget, mean_residual_bias_proposal, parse_proposal


def proposal(edit=None):
    return {
        "schema_version": 1,
        "proposal_id": "test-edit",
        "hypothesis": "test",
        "intended_effect": "test",
        "predicted_tradeoffs": "test",
        "edits": [edit or {
            "parameter": "action_out.1.bias",
            "operation": "add",
            "indices": [[0]],
            "values": [0.001],
            "rationale": "synthetic test",
        }],
    }


def test_parse_sparse_proposal():
    parsed = parse_proposal(proposal())
    assert parsed.edits[0].parameter == "action_out.1.bias"
    assert parsed.edits[0].indices == ((0,),)


@pytest.mark.parametrize("operation", ["multiply", "python", ""])
def test_rejects_non_whitelisted_operations(operation):
    row = proposal()["edits"][0] | {"operation": operation}
    with pytest.raises(ValueError):
        parse_proposal(proposal(row))


def test_rejects_arbitrary_parameter_and_duplicate_index():
    row = proposal()["edits"][0] | {"parameter": "encoder.backbone.weight"}
    with pytest.raises(ValueError, match="not intervention-eligible"):
        parse_proposal(proposal(row))
    row = proposal()["edits"][0] | {"indices": [[0], [0]], "values": [0.001, 0.002]}
    with pytest.raises(ValueError, match="duplicate coordinate"):
        parse_proposal(proposal(row))


def test_state_output_is_explicit_negative_control():
    row = proposal()["edits"][0] | {"parameter": "state_out.1.bias"}
    with pytest.raises(ValueError, match="allow_negative_control"):
        parse_proposal(proposal(row))
    assert parse_proposal(proposal(row), allow_negative_control=True).edits[0].parameter.startswith("state_out.")


def test_edit_budget_rejects_invalid_values():
    with pytest.raises(ValueError):
        EditBudget(max_changed_parameters=0)
    with pytest.raises(ValueError):
        EditBudget(max_fraction=1.1)


def test_mean_residual_bias_is_deterministic_and_development_only():
    residuals = [[0.02, -0.003], [0.04, 0.001]]
    left = mean_residual_bias_proposal(residuals, partition="development", max_abs_delta=0.01)
    right = mean_residual_bias_proposal(residuals, partition="development", max_abs_delta=0.01)
    assert left == right
    assert left.edits[0].indices == ((0,), (1,))
    assert left.edits[0].values == (0.01, -0.001)
    with pytest.raises(ValueError, match="development"):
        mean_residual_bias_proposal(residuals, partition="confirmation")
