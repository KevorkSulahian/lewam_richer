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


def test_random_control_preserves_sample_norm_and_removes_hook():
    import torch
    from weight_space_repair.diagnosis_controls import random_prediction

    class Toy(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.layer = torch.nn.Identity()
            self.fail = False

        def predict_actions(self, z, pad, action_noise):
            value = self.layer(z)
            if self.fail:
                raise RuntimeError("prediction failed")
            return value

    model = Toy()
    z = torch.arange(24, dtype=torch.float32).reshape(2, 3, 4)
    prediction = random_prediction(model, "layer", z, None, None, 7)
    torch.testing.assert_close(prediction.flatten(1).norm(dim=1), z.flatten(1).norm(dim=1))
    assert torch.equal(prediction, random_prediction(model, "layer", z, None, None, 7))
    assert not model.layer._forward_hooks
    model.fail = True
    with pytest.raises(RuntimeError):
        random_prediction(model, "layer", z, None, None, 7)
    assert not model.layer._forward_hooks


def test_controls_weight_cases_equally():
    from weight_space_repair.diagnosis_controls import summarize
    rows = [dict(case_index=0, success=False, zero=4., random=[1., 1., 1.])]*3
    rows += [dict(case_index=1, success=False, zero=2., random=[1., 1., 1.])]
    rows += [dict(case_index=2, success=True, zero=1., random=[1., 1., 1.])]*3
    result = summarize(rows, "positive")
    assert result["difference_of_contrasts"] == 2.
    assert result["failure_cases"] == 2
    assert result["success_cases"] == 1


def test_warning_recovery_keeps_strict_failure_and_rejects_turn_error(tmp_path):
    import json
    from weight_space_repair.diagnosis_pilot import retain_exploratory_replies
    from weight_space_repair.checkpoints import sha256_file

    source = tmp_path/"source"
    source.mkdir()
    (source/"evidence.json").write_text(json.dumps(dict(models={
        k:dict(observations=[]) for k in ("original", "rich")})))
    (tmp_path/"intent.json").write_text(json.dumps(dict(source_root=str(source))))
    warning = ("Code Mode is unavailable because code-mode host is disabled. Code mode will fail closed; "
               "enable `features.code_mode_host` and install `codex-code-mode-host`.")
    for label in ("X", "Y"):
        reply = dict(schema_version=1, network_label=label, assessment="Insufficient evidence",
            edit_justified=False, edit_assessment="No coordinates", hypotheses=[], additional_evidence_needed="Controls")
        events = [dict(type="item.completed", item=dict(type="error", message=warning)),
            dict(type="turn.started"), dict(type="item.completed", item=dict(type="agent_message", text=json.dumps(reply))),
            dict(type="turn.completed", usage=dict(input_tokens=10, output_tokens=10))]
        (tmp_path/f"{label}_raw.json").write_text(json.dumps(dict(returncode=0,
            stdout="\n".join(json.dumps(e) for e in events))))
        (tmp_path/f"{label}_result.json").write_text(json.dumps(dict(valid=False)))
    digest = sha256_file(tmp_path/"X_result.json")
    retain_exploratory_replies(tmp_path)
    assert sha256_file(tmp_path/"X_result.json") == digest
    recovered = json.loads((tmp_path/"exploratory_replies.json").read_text())
    assert recovered["results"][0]["strict_run_valid"] is False
    with pytest.raises(ValueError, match="already recorded"):
        retain_exploratory_replies(tmp_path)
    (tmp_path/"exploratory_replies.json").unlink()  # isolated synthetic fixture only
    raw = json.loads((tmp_path/"Y_raw.json").read_text())
    raw["stdout"] += '\n'+json.dumps(dict(type="turn.failed"))
    (tmp_path/"Y_raw.json").write_text(json.dumps(raw))
    with pytest.raises(ValueError, match="exact fail-closed"):
        retain_exploratory_replies(tmp_path)
