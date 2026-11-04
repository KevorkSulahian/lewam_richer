import pytest

torch = pytest.importorskip("torch")

from weight_space_repair.activation_interventions import (
    action_component_paths,
    capture_action_activations,
    compare_component_ablations,
    compare_state_output_negative_control,
)


class TinyBlock(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.qkv_action = torch.nn.Linear(2, 6, bias=False)
        self.out_action = torch.nn.Linear(2, 2, bias=False)
        self.mlp_action = torch.nn.Sequential(torch.nn.Linear(2, 3), torch.nn.GELU(), torch.nn.Linear(3, 2))
        with torch.no_grad():
            for parameter in self.parameters():
                parameter.fill_(0.1)


class TinyPolicy(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.blocks = torch.nn.ModuleList([TinyBlock()])
        self.action_out = torch.nn.Linear(2, 1)
        self.state_out = torch.nn.Linear(2, 1)
        self.action_head = "flow"
        self.n_flow_steps = 2

    def predict_actions(self, history, history_pad, *, z_goal=None, h_norm=None, action_noise=None):
        state = history
        for _ in range(self.n_flow_steps):
            state = state + self.blocks[0].out_action(state)
            state = state + self.blocks[0].mlp_action(state)
            self.state_out(state)
        return self.action_out(state) + action_noise


def test_captures_action_components_and_removes_hooks():
    model = TinyPolicy()
    paths = action_component_paths(model)
    assert paths == ["blocks.0.qkv_action", "blocks.0.out_action", "blocks.0.mlp_action"]
    before = len(model.blocks[0].out_action._forward_hooks)
    with capture_action_activations(model, ["blocks.0.out_action"]) as captured:
        model.blocks[0].out_action(torch.ones(1, 2))
    assert captured["blocks.0.out_action"][0]["calls"] == 1
    assert len(model.blocks[0].out_action._forward_hooks) == before


def test_component_ablation_is_matched_and_removes_hooks():
    model = TinyPolicy()
    history = torch.tensor([[[0.4, -0.2]]])
    padding = torch.zeros((1, 1), dtype=torch.bool)
    noise = torch.zeros((1, 1, 1))
    result = compare_component_ablations(
        model, ["blocks.0.out_action", "blocks.0.mlp_action"], history, padding, noise
    )
    assert len(result["baseline_action_activation"]["blocks.0.out_action"]) == model.n_flow_steps
    assert all(row["call_count"] == model.n_flow_steps for row in result["ablations"].values())
    assert all(not row["effect"]["exact"] for row in result["ablations"].values())
    assert len(model.blocks[0].out_action._forward_hooks) == 0
    assert len(model.blocks[0].mlp_action._forward_hooks) == 0


def test_rejects_non_action_or_unknown_components():
    model = TinyPolicy()
    history = torch.ones((1, 1, 2))
    with pytest.raises(ValueError, match="not an allowed"):
        compare_component_ablations(model, ["action_out"], history, torch.zeros((1, 1), dtype=torch.bool), torch.zeros((1, 1, 1)))
    with pytest.raises(ValueError, match="does not exist"):
        compare_component_ablations(model, ["blocks.1.out_action"], history, torch.zeros((1, 1), dtype=torch.bool), torch.zeros((1, 1, 1)))


def test_state_output_is_a_direct_policy_negative_control():
    model = TinyPolicy()
    result = compare_state_output_negative_control(
        model, torch.ones((1, 1, 2)), torch.zeros((1, 1), dtype=torch.bool), torch.zeros((1, 1, 1))
    )
    assert result["effect"]["exact"]
    assert result["call_count"] == model.n_flow_steps
    assert len(model.state_out._forward_hooks) == 0
