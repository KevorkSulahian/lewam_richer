import pytest

torch = pytest.importorskip("torch")

from weight_space_repair.checkpoints import apply_proposal, compare_action_predictions, load_state_dict
from weight_space_repair.proposals import EditBudget, parse_proposal


class TinyPolicy(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.action_out = torch.nn.Sequential(torch.nn.Identity(), torch.nn.Linear(2, 1))
        self.state_out = torch.nn.Sequential(torch.nn.Identity(), torch.nn.Linear(2, 1))

    def predict_actions(self, history, history_pad, *, z_goal=None, h_norm=None, action_noise=None):
        return self.action_out(history) + action_noise


def test_bounded_edit_is_copied_and_reloadable(tmp_path, monkeypatch):
    source = tmp_path / "source.pt"
    output = tmp_path / "edited.pt"
    torch.manual_seed(4)
    original = {
        "action_out.1.weight": torch.zeros(1, 2),
        "action_out.1.bias": torch.zeros(1),
        "state_out.1.weight": torch.zeros(1, 2),
        "state_out.1.bias": torch.zeros(1),
    }
    torch.save(original, source)

    # Avoid requiring the full LeWAM runtime for this numerical contract test.
    from lewam.models import lewam as model_module

    class TinyModel(TinyPolicy):
        def load_state_dict(self, state_dict, strict=True):
            assert set(state_dict) == set(original)
            return super().load_state_dict(state_dict, strict=strict)

    monkeypatch.setattr(model_module, "build_model", lambda config: TinyModel())
    config = tmp_path / "config.json"
    config.write_text('{"d_model": 2}', encoding="utf-8")
    edit = {
        "schema_version": 1,
        "proposal_id": "one-coordinate",
        "hypothesis": "synthetic",
        "intended_effect": "synthetic",
        "predicted_tradeoffs": "synthetic",
        "edits": [{
            "parameter": "action_out.1.bias",
            "operation": "add",
            "indices": [[0]],
            "values": [0.005],
            "rationale": "test",
        }],
    }
    manifest = apply_proposal(
        source, config, parse_proposal(edit), output,
        budget=EditBudget(max_changed_parameters=1, max_fraction=1, max_abs_delta=0.01, max_l2_delta=0.01),
    )
    assert manifest["changed_parameter_count"] == 1
    assert torch.equal(load_state_dict(source)["action_out.1.bias"], torch.zeros(1))
    assert torch.equal(load_state_dict(output)["action_out.1.bias"], torch.tensor([0.005]))
    assert output.with_suffix(".pt.manifest.json").exists()
    with pytest.raises(FileExistsError):
        apply_proposal(source, config, parse_proposal(edit), output)


def test_edit_budget_and_shape_are_enforced(tmp_path, monkeypatch):
    source = tmp_path / "source.pt"
    torch.save({
        "action_out.1.weight": torch.zeros(1, 1),
        "action_out.1.bias": torch.zeros(1),
    }, source)
    from lewam.models import lewam as model_module

    class OneParameterModel(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.action_out = torch.nn.Sequential(torch.nn.Identity(), torch.nn.Linear(1, 1))

    monkeypatch.setattr(model_module, "build_model", lambda config: OneParameterModel())
    config = tmp_path / "config.json"
    config.write_text("{}", encoding="utf-8")
    bad = parse_proposal({
        "schema_version": 1, "proposal_id": "bad", "hypothesis": "x", "intended_effect": "x",
        "predicted_tradeoffs": "x", "edits": [{
            "parameter": "action_out.1.bias", "operation": "add", "indices": [[1]], "values": [0.001],
            "rationale": "out of range",
        }],
    })
    with pytest.raises(ValueError, match="out of bounds"):
        apply_proposal(source, config, bad, tmp_path / "bad.pt")

    too_large = parse_proposal({
        "schema_version": 1, "proposal_id": "large", "hypothesis": "x", "intended_effect": "x",
        "predicted_tradeoffs": "x", "edits": [{
            "parameter": "action_out.1.bias", "operation": "add", "indices": [[0]], "values": [1.0],
            "rationale": "over budget",
        }],
    })
    with pytest.raises(ValueError, match="magnitude"):
        apply_proposal(
            source, config, too_large, tmp_path / "large.pt",
            budget=EditBudget(max_changed_parameters=1, max_fraction=1, max_abs_delta=0.01, max_l2_delta=0.01),
        )


def test_shared_noise_prediction_comparison():
    reference = TinyPolicy()
    candidate = TinyPolicy()
    candidate.load_state_dict(reference.state_dict())
    history = torch.tensor([[0.2, -0.5]])
    pad = torch.zeros((1, 1), dtype=torch.bool)
    noise = torch.tensor([[[0.25]]])
    assert compare_action_predictions(reference, candidate, history, pad, noise)["exact"]
    with torch.no_grad():
        candidate.action_out[1].bias.add_(0.1)
    result = compare_action_predictions(reference, candidate, history, pad, noise)
    assert not result["exact"]
    assert result["max_abs_difference"] == pytest.approx(0.1)
