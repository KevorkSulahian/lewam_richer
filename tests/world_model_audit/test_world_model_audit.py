"""Fast CPU unit tests for experiments/world_model_audit."""

from __future__ import annotations

import copy
import json
import types
from pathlib import Path

import numpy as np
import pytest
import torch
import torch.nn as nn

import lewam.models.lewam as lewam_mod
from experiments.world_model_audit.analyse import (
    analyse_directory,
    auroc_mann_whitney,
    calibrate_from_seed42,
    calibrate_online_threshold,
    empirical_step_call_probs,
    evaluate_online_alarm,
    evaluate_timer_alarm,
    exact_mcnemar_p,
    paired_bootstrap_ci,
    wilson_ci,
    within_task_early_warning_summary,
)
from experiments.world_model_audit.benchmarks import BENCHMARKS, PRIMARY_8_TASKS
from experiments.world_model_audit.planners import AuditedLeWAMPlanner
from experiments.world_model_audit.stream_dissection import partition_parameter_names, perturb_stream_copy
from lewam.eval.planners import LeWAMPlanner
from lewam.eval.policy import LeWAMPolicy


class _TinyEncoder(nn.Module):
    def __init__(self, z_dim: int):
        super().__init__()
        self.net = nn.Sequential(nn.AdaptiveAvgPool2d((2, 2)), nn.Flatten(), nn.Linear(12, z_dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def _make_tiny_lewam(seed: int = 0) -> tuple[lewam_mod.LeWAM, dict]:
    torch.manual_seed(seed)
    cfg = dict(
        encoder_backbone="resnet18dp",
        encoder_size="tiny",
        img_size=16,
        z_dim=16,
        proj_hidden=32,
        d_model=32,
        n_heads=4,
        depth=2,
        dropout=0.0,
        n_flow_steps=2,
        fs=2,
        num_actions_pred=4,
        num_states_pred=1,
        history_len=2,
        history_stride=2,
        goal_type="sampled",
        H_max=4,
        action_raw_dim=2,
        action_head="flow",
        state_head="mse",
        flow_alpha_act=1.0,
        num_views=1,
        views=["pixels"],
        goal_views=["pixels"],
        goal_view_indices=[0],
        action_mean=[0.0, 0.0],
        action_std=[1.0, 1.0],
    )
    orig_builder = lewam_mod.build_encoder
    lewam_mod.build_encoder = lambda backbone, z_dim, proj_hidden, **kw: _TinyEncoder(z_dim)
    try:
        model = lewam_mod.LeWAM(cfg).eval()
    finally:
        lewam_mod.build_encoder = orig_builder
    return model, cfg


def _dummy_env(num_envs: int = 2, action_dim: int = 2):
    env = types.SimpleNamespace()
    env.num_envs = num_envs
    env.action_space = types.SimpleNamespace(shape=(num_envs, action_dim))
    return env


def _dummy_info(num_envs: int = 2, step_seed: int = 0) -> dict:
    g = torch.Generator().manual_seed(step_seed)
    return {
        "pixels": torch.randn(num_envs, 3, 16, 16, generator=g),
        "goal": torch.randn(num_envs, 3, 16, 16, generator=g),
        "terminated": np.zeros(num_envs, dtype=bool),
    }


def test_benchmarks_registry_complete():
    assert len(PRIMARY_8_TASKS) == 8
    assert len(BENCHMARKS) == 10
    assert "transport" in BENCHMARKS and "toolhang" in BENCHMARKS
    for t in BENCHMARKS:
        spec = BENCHMARKS[t]
        assert spec.eval_budget > spec.goal_offset_steps
        assert spec.long_eval_budget > spec.long_goal_offset_steps


@pytest.mark.parametrize("mode", ["reactive", "best_of_k", "grad", "cem", "steer"])
def test_exact_action_parity_with_vanilla(mode: str):
    model, cfg = _make_tiny_lewam(seed=7)
    env = _dummy_env(num_envs=2, action_dim=2)

    shared = dict(
        model=model, cfg=cfg, frameskip=2, action_dim=2, h0=2.0, flow_seed=123,
    )
    if mode == "reactive":
        vanilla = LeWAMPolicy(num_exec_actions=2, **shared)
    else:
        vanilla = LeWAMPlanner(
            plan_mode=mode, num_proposals=4, rollout_steps=2, exec_actions_per_plan=2,
            grad_steps=2, grad_tr=0.01, grad_all_k=True, cem_iters=2, cem_elites=2,
            steer_steps=2, steer_k=2, **shared,
        )
    audited = AuditedLeWAMPlanner(
        audit_mode=mode, num_proposals=4, rollout_steps=2, exec_actions_per_plan=2,
        grad_steps=2, grad_tr=0.01, grad_all_k=True, cem_iters=2, cem_elites=2,
        steer_steps=2, steer_k=2, **shared,
    )
    vanilla.set_env(env)
    audited.set_env(env)

    for step in range(4):  # 2 full replans (fs=2)
        info = _dummy_info(num_envs=2, step_seed=10 + step)
        a_ref = vanilla.get_action(info)
        a_aud = audited.get_action(info)
        np.testing.assert_allclose(a_aud, a_ref, atol=1e-5, rtol=1e-5)

    traces = audited.get_traces()
    assert len(traces) == 2
    assert len(traces[0]) == 2  # 2 replans
    # On replan 1 (second replan), realized surprise & open_loop_drift must be finite floats
    r1 = traces[0][1]
    assert r1["surprise_1step"] is not None and r1["surprise_1step"] >= 0.0
    assert r1["open_loop_drift"] is not None and r1["open_loop_drift"] >= 0.0
    assert r1["goal_dist_now"] >= 0.0
    if mode == "grad":
        assert r1["plan_called"] is True
        assert r1["cost_warm"] is not None and r1["cost_opt"] is not None
        assert r1["proposal_dispersion"] is not None and r1["proposal_dispersion"] >= 0.0
        assert r1["plan_policy_drift"] is not None and r1["plan_policy_drift"] >= 0.0


def test_adaptive_gate_and_random_gate():
    model, cfg = _make_tiny_lewam(seed=11)
    env = _dummy_env(num_envs=2, action_dim=2)
    shared = dict(
        model=model, cfg=cfg, frameskip=2, action_dim=2, h0=2.0, flow_seed=42,
        num_proposals=4, rollout_steps=2, exec_actions_per_plan=2, grad_steps=2, grad_tr=0.01,
    )

    # Low threshold -> triggers on replan 1 (after warmup=1)
    pol_low = AuditedLeWAMPlanner(
        audit_mode="adaptive_gate", gate_signal="surprise_1step",
        gate_threshold=-1.0, gate_warmup_replans=1, **shared,
    )
    pol_low.set_env(env)
    for s in range(4):
        pol_low.get_action(_dummy_info(2, 100 + s))
    assert pol_low.get_traces()[0][0]["plan_called"] is False
    assert pol_low.get_traces()[0][1]["plan_called"] is True

    # High threshold -> never triggers
    pol_hi = AuditedLeWAMPlanner(
        audit_mode="adaptive_gate", gate_signal="surprise_1step",
        gate_threshold=1e9, gate_warmup_replans=1, **shared,
    )
    pol_hi.set_env(env)
    for s in range(4):
        pol_hi.get_action(_dummy_info(2, 100 + s))
    assert all(not r["plan_called"] for ep in pol_hi.get_traces() for r in ep)

    # Random gate with p=[0.0, 1.0] -> exact pattern [False, True]
    pol_rand = AuditedLeWAMPlanner(
        audit_mode="random_gate", random_gate_probs=[0.0, 1.0], random_gate_seed=0, **shared,
    )
    pol_rand.set_env(env)
    for s in range(4):
        pol_rand.get_action(_dummy_info(2, 100 + s))
    assert pol_rand.get_traces()[0][0]["plan_called"] is False
    assert pol_rand.get_traces()[0][1]["plan_called"] is True


def test_surprise_adaptive_trust_region():
    model, cfg = _make_tiny_lewam(seed=13)
    env = _dummy_env(num_envs=2, action_dim=2)
    pol = AuditedLeWAMPlanner(
        model=model, cfg=cfg, frameskip=2, action_dim=2, h0=2.0, flow_seed=42,
        audit_mode="surprise_tr", num_proposals=4, rollout_steps=2, exec_actions_per_plan=2,
        grad_steps=2, grad_tr=0.01, tr_alpha=5.0, tr_scale=1e-4,  # tiny scale ensures excess > 0
    )
    pol.set_env(env)
    for s in range(4):
        pol.get_action(_dummy_info(2, 200 + s))
    tr0 = pol.get_traces()[0][0]["grad_tr_eff"]
    tr1 = pol.get_traces()[0][1]["grad_tr_eff"]
    assert tr0 == pytest.approx(0.01)
    assert tr1 > 0.01  # surprise exceeded tr_scale -> trust region tightened


def test_pessimistic_ensemble_identical_and_independent_seeds():
    m1, cfg = _make_tiny_lewam(seed=21)
    m_same = copy.deepcopy(m1)
    m_diff, _ = _make_tiny_lewam(seed=99)
    env = _dummy_env(num_envs=2, action_dim=2)
    shared = dict(
        model=m1, cfg=cfg, frameskip=2, action_dim=2, h0=2.0, flow_seed=5,
        audit_mode="pessimistic_ensemble", num_proposals=4, rollout_steps=2,
        exec_actions_per_plan=2, grad_steps=2, grad_tr=0.0, ensemble_lambda=0.5,
    )

    pol_same = AuditedLeWAMPlanner(ensemble_model=m_same, **shared)
    pol_same.set_env(env)
    for s in range(4):
        pol_same.get_action(_dummy_info(2, 300 + s))
    dis_same = pol_same.get_traces()[0][0]["ensemble_disagreement"]
    assert dis_same is not None and dis_same < 1e-3  # identical models -> ~0 disagreement

    pol_diff = AuditedLeWAMPlanner(ensemble_model=m_diff, **shared)
    pol_diff.set_env(env)
    for s in range(4):
        pol_diff.get_action(_dummy_info(2, 300 + s))
    dis_diff = pol_diff.get_traces()[0][0]["ensemble_disagreement"]
    assert dis_diff is not None and np.isfinite(dis_diff) and dis_diff > 1e-4

    # M=4 coordinate-invariant pessimistic ensemble (4 independently seeded encoders)
    m3, _ = _make_tiny_lewam(seed=101)
    m4, _ = _make_tiny_lewam(seed=102)
    pol_m4_same = AuditedLeWAMPlanner(ensemble_models=[copy.deepcopy(m1), copy.deepcopy(m1), copy.deepcopy(m1)], **shared)
    pol_m4_same.set_env(env)
    for s in range(4):
        pol_m4_same.get_action(_dummy_info(2, 300 + s))
    assert pol_m4_same.get_traces()[0][0]["ensemble_disagreement"] < 1e-3

    pol_m4_diff = AuditedLeWAMPlanner(ensemble_models=[m_diff, m3, m4], **shared)
    pol_m4_diff.set_env(env)
    for s in range(4):
        pol_m4_diff.get_action(_dummy_info(2, 300 + s))
    dis_m4 = pol_m4_diff.get_traces()[0][0]["ensemble_disagreement"]
    assert dis_m4 is not None and np.isfinite(dis_m4) and dis_m4 > 1e-4


def test_stream_dissection_norm_matched_and_isolated():
    model, _ = _make_tiny_lewam(seed=31)
    parts = partition_parameter_names(model)
    assert len(parts["dynamics"]) > 0 and len(parts["policy"]) > 0 and len(parts["encoder"]) > 0

    for stream in ("dynamics", "policy"):
        pert, summary = perturb_stream_copy(model, stream=stream, sigma=0.05, seed=7)
        assert summary.n_tensors > 0
        assert summary.realized_rel_norm == pytest.approx(0.05, abs=1e-4)
        assert summary.untouched_max_diff == 0.0
        # Double-check complement tensors explicitly
        for (n1, p1), (n2, p2) in zip(model.named_parameters(), pert.named_parameters()):
            assert n1 == n2
            if model.param_group_of(n1) != stream:
                assert torch.equal(p1, p2)


def test_statistical_helpers_and_out_of_sample_analysis(tmp_path: Path):
    lo, hi = wilson_ci(8, 10)
    assert 0.45 < lo < 0.8 < hi < 0.99

    mc = exact_mcnemar_p([True] * 10 + [False] * 2, [False] * 10 + [False] * 2)
    assert mc["a_only"] == 10 and mc["b_only"] == 0 and mc["p_value"] < 0.01

    boot = paired_bootstrap_ci([1.0] * 20, [0.0] * 20, n_boot=500, seed=0)
    assert boot["diff"] == pytest.approx(1.0) and boot["ci_lo"] == pytest.approx(1.0)

    assert auroc_mann_whitney(np.array([1, 1, 0, 0]), np.array([0.9, 0.8, 0.2, 0.1])) == pytest.approx(1.0)
    assert auroc_mann_whitney(np.array([1, 1, 0, 0]), np.array([0.1, 0.2, 0.8, 0.9])) == pytest.approx(0.0)
    assert auroc_mann_whitney(np.array([1, 0, 1, 0]), np.array([0.5, 0.5, 0.5, 0.5])) == pytest.approx(0.5)

    # Synthetic calibration (seed 42) + held-out test (seeds 0, 1) where failures have higher surprise
    def _make_run(seed: int, tag: str = "s1_grad_s5_tr0.01") -> dict:
        eps = []
        for i in range(20):
            ok = i < 10
            base = 0.2 if ok else 0.8
            n_r = 4 if ok else 8
            replans = [
                {
                    "replan_idx": k,
                    "env_step": k * 5,
                    "plan_called": True,
                    "replan_ms": 5.0,
                    "surprise_1step": None if k == 0 else base + 0.01 * (i % 5),
                    "open_loop_drift": None if k == 0 else base,
                    "goal_dist_now": base,
                    "cost_warm": base + 0.1,
                    "cost_opt": base,
                    "cost_drop": 0.1,
                    "proposal_dispersion": base,
                    "plan_policy_drift": base,
                    "grad_tr_eff": 0.01,
                    "ensemble_disagreement": None,
                }
                for k in range(n_r)
            ]
            eps.append({"env_idx": i, "dataset_episode": i, "start_step": 0, "success": ok, "num_replans": n_r, "replans": replans})
        return {"tag": tag, "task": "pusht", "seed": seed, "episodes": eps}

    r42, r0, r1 = _make_run(42), _make_run(0), _make_run(1)
    cal = calibrate_from_seed42(r42, gate_signal="surprise_1step", target_plan_frac=0.30)
    assert np.isfinite(cal["gate_threshold"]) and cal["tr_scale"] > 0.0
    assert empirical_step_call_probs([r0])[0] == pytest.approx(1.0)

    tau = calibrate_online_threshold(r42["episodes"], "surprise_1step", keep_ok_frac=0.95)
    alarm = evaluate_online_alarm(r0["episodes"] + r1["episodes"], "surprise_1step", tau)
    assert alarm["ok_kept_rate"] >= 0.90
    assert alarm["fail_caught_rate"] == pytest.approx(1.0)
    assert alarm["fail_steps_saved_rate"] > 0.5

    timer = evaluate_timer_alarm(r42["episodes"], r0["episodes"] + r1["episodes"])
    assert timer["ok_kept_rate"] == pytest.approx(1.0)

    ew = within_task_early_warning_summary({("pusht", 42): r42, ("pusht", 0): r0, ("pusht", 1): r1}, horizon_calls=4)
    assert ew["macro_within_task_auroc"]["surprise_1step"] == pytest.approx(1.0)

    # Full directory analysis + numbers.tex export
    for s, d in ((42, r42), (0, r0), (1, r1)):
        (tmp_path / f"s1_grad_s5_tr0.01_seed{s}.json").write_text(json.dumps(d), encoding="utf-8")
    out_json = tmp_path / "summary.json"
    out_tex = tmp_path / "numbers.tex"
    summary = analyse_directory(tmp_path, out_json, out_tex)
    assert summary["num_result_files"] == 3
    assert out_tex.is_file() and "\\newcommand{\\auditNumruns}{3}" in out_tex.read_text(encoding="utf-8")
