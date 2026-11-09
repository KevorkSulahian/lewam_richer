import copy
import json
import sys

import numpy as np
import pytest
import torch

from weight_space_repair.baselines import make_baselines
from weight_space_repair.comparison import summarize, validate_contract, checkpoint_diff
from weight_space_repair.evidence import evidence_prompts, check_hash
from weight_space_repair.llm_harness import run_proposer
from weight_space_repair.native import rollout
from weight_space_repair.proposals import EditBudget
from weight_space_repair.report import verified_files


class Tiny(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = torch.nn.Linear(2, 2)
        self.action_out = torch.nn.Sequential(torch.nn.Identity(), torch.nn.Linear(2, 1))

    def predict_actions(self, z, pad, *, action_noise):
        return self.action_out(z) + action_noise


def test_gradient_baseline_improves_fixed_target_without_source_mutation():
    torch.manual_seed(3)
    model = Tiny().eval()
    before = copy.deepcopy(model.state_dict())
    z = torch.ones(3, 2, 2)
    pad = torch.zeros(3, 2, dtype=torch.bool)
    noise = torch.zeros(3, 2, 1)
    target = model.predict_actions(z, pad, action_noise=noise).detach() + .1
    bank = dict(z=z, pad=pad, noise=noise, target=target)
    b = EditBudget(max_changed_parameters=1, max_fraction=1, max_abs_delta=.01, max_l2_delta=.005)
    proposals, receipt = make_baselines(model, bank, b, seed=4, partition="development",
                                       target_description="synthetic test target only")
    assert all(torch.equal(v, before[n]) for n, v in model.state_dict().items())
    assert receipt["gradient_evaluations"] == 1
    gradient = proposals["D"]
    assert sum(len(e.values) for e in gradient.edits) == 1
    assert all(abs(v) <= .005 for e in gradient.edits for v in e.values)
    loss_before = ((model.predict_actions(z, pad, action_noise=noise)-target)**2).mean()
    with torch.no_grad():
        for edit in gradient.edits:
            for index, value in zip(edit.indices, edit.values):
                dict(model.named_parameters())[edit.parameter][index] += value
    loss_after = ((model.predict_actions(z, pad, action_noise=noise)-target)**2).mean()
    assert loss_after < loss_before
    assert all(torch.equal(v, before[n]) for n, v in model.state_dict().items() if n.startswith("encoder."))
    with pytest.raises(ValueError, match="development"):
        make_baselines(model, bank, b, seed=4, partition="confirmation", target_description="x")


def test_clustered_comparison_counts_and_shared_draws():
    rows = [dict(initialization=i, flow_seed=s, outcomes=dict(A=i == 0, D=True, E=i == 1))
            for i in range(2) for s in (10, 11)]
    result = summarize(rows, replicates=100, seed=2)
    assert result["D_minus_A"]["difference"] == .5
    assert result["D_minus_A"]["independent_initializations"] == 2
    assert result["D_minus_A"]["paired_rollouts"] == 4
    assert result["E_minus_A"]["repaired"] == 2
    assert result["E_minus_A"]["regressed"] == 2
    assert result["E_minus_A"]["conditional_preservation"] == 0
    assert result["E_minus_D"]["difference"] == -.5
    with pytest.raises(ValueError, match="duplicate"):
        summarize(rows + [rows[0]], replicates=100, seed=2)
    with pytest.raises(ValueError, match="unequal"):
        summarize(rows[:-1], replicates=100, seed=2)
    with pytest.raises(ValueError, match="missing arm"):
        summarize([rows[0], {**rows[1], "outcomes": dict(A=True)}], replicates=100, seed=2)


def test_evidence_arm_difference_and_confirmation_exclusion(tmp_path):
    bundle = dict(partition="development", pair=["observed failure"],
                  parameter_shapes={"action_out.1.bias": [7]}, diagnostics={"ablation": "null"})
    prompts = evidence_prompts(bundle, EditBudget())
    assert "observed failure" in prompts["plain"]
    assert "ablation" not in prompts["plain"]
    assert "ablation" in prompts["diagnostic"]
    bundle["partition"] = "confirmation"
    with pytest.raises(ValueError, match="confirmation"):
        evidence_prompts(bundle, EditBudget())
    source = tmp_path / "source"
    source.write_text("changed")
    with pytest.raises(ValueError, match="hash mismatch"):
        check_hash(source, "0" * 64)


def test_proposer_failure_preserves_attempt_metadata(tmp_path):
    response = run_proposer("x", command=("/does-not-exist",), codex_home=tmp_path)
    assert response["returncode"] == -1 and response["failure"] == "launch_error"
    response = run_proposer("x", command=(sys.executable, "-c", "import time; print('partial', flush=True); time.sleep(5)"),
                            codex_home=tmp_path, timeout=.2)
    assert response["failure"] == "timeout" and "partial" in response["stdout"]


def test_failed_rollout_is_preserved_and_cannot_be_retried(tmp_path):
    class FlowTiny(Tiny):
        goal_type = "none"
        action_head = "flow"
    model = FlowTiny()
    cfg = dict(action_mean=[0]*7, action_std=[1]*7, history_len=2, history_stride=1,
               num_actions_pred=10, goal_type="none")
    class BrokenRuntime:
        def reset(self, *args, **kwargs):
            return np.zeros((224, 224, 3), np.uint8)
        def state(self):
            return np.zeros(3)
    path = tmp_path / "attempt"
    with pytest.raises(ValueError, match="locked"):
        rollout(model, cfg, BrokenRuntime(), "xml", np.zeros(3),
                dict(flow_seed=1, environment_seed=1, horizon=4, state_sha256="bad", rgb_sha256="bad"),
                path, maximum_seconds=1)
    assert (path / "intent.json").exists() and (path / "partial_trace.npz").exists()
    assert "locked" in json.loads((path / "failure.json").read_text())["error"]
    with pytest.raises(FileExistsError):
        rollout(model, cfg, BrokenRuntime(), "xml", np.zeros(3), {}, path, maximum_seconds=1)


def test_contract_hash_and_confirmation_gates(tmp_path):
    from weight_space_repair.checkpoints import sha256_file
    source = tmp_path / "source"
    source.write_text("frozen source")
    path = str(source)
    budget = dict(max_changed_parameters=1, max_fraction=.0001, max_abs_delta=.01, max_l2_delta=.1)
    c = dict(stage="development", paid_cap_usd=0, horizon=4, maximum_seconds=10,
        maximum_case_seconds=2, bootstrap_replicates=10, environment_seeds=[1, 3], flow_seeds=[2],
        arms=dict(A=path, B=path), config=path, dataset=path, excluded_initializations=[],
        hashes={path: sha256_file(source)}, source_checkpoint_sha256=sha256_file(source), arm_budgets=dict(B=budget))
    contract = tmp_path / "contract.json"
    contract.write_text(json.dumps(c))
    validate_contract(c, contract)
    source.write_text("tampered")
    with pytest.raises(ValueError, match="hash mismatch"):
        validate_contract(c, contract)
    source.write_text("frozen source")
    c["stage"] = "confirmation"
    c["selection_lock"] = str(tmp_path / "lock.json")
    (tmp_path / "lock.json").write_text(json.dumps(dict(status="frozen", contract_sha256="bad")))
    with pytest.raises(ValueError, match="selection lock"):
        validate_contract(c, contract)
    (tmp_path / "lock.json").write_text(json.dumps(dict(status="frozen", contract_sha256=sha256_file(contract),
                                                       confirmation_outcomes_opened=False)))
    with pytest.raises(ValueError, match="six"):
        validate_contract(c, contract)


def test_attention_mask_and_encoder_are_immutable_in_checkpoint_comparison():
    source = {"attends": torch.tensor([True, False]), "encoder.weight": torch.ones(1),
              "action_out.1.bias": torch.zeros(1)}
    candidate = {k: v.clone() for k, v in source.items()}
    assert checkpoint_diff(source, candidate) == (0, 0, 0)
    candidate["action_out.1.bias"] += .005
    count, norm, maximum = checkpoint_diff(source, candidate)
    assert count == 1 and norm == pytest.approx(.005) and maximum == pytest.approx(.005)
    candidate["attends"][0] = False
    with pytest.raises(ValueError, match="non-eligible"):
        checkpoint_diff(source, candidate)


def test_report_rejects_changed_evidence(tmp_path):
    from weight_space_repair.checkpoints import sha256_file
    data = tmp_path / "data.json"
    data.write_text('{"success": false}')
    (tmp_path / "completion.json").write_text(json.dumps(dict(status="complete", files={"data.json": sha256_file(data)})))
    assert verified_files(tmp_path)["status"] == "complete"
    data.write_text('{"success": true}')
    with pytest.raises(ValueError, match="hash mismatch"):
        verified_files(tmp_path)
