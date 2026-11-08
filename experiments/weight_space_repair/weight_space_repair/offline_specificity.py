"""Exploratory offline specificity study on saved Square frames.

Builds a bank of fixed observations/noise from hash-verified saved videos, then
(1) compares per-observation zero-ablation effects with a norm-matched random
replacement control and (2) evaluates bounded sparse edit arms for prediction-level
movement toward a proxy corrective target versus drift on preserved cases.
No simulator actions, training, or LLM calls are used.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import re

import numpy as np
import torch

from lewam.models.lewam import build_model
from lewam.rich_supervision.provenance import file_sha256

from .activation_interventions import action_component_paths
from .checkpoints import apply_proposal, load_state_dict
from .proposals import EditBudget, mean_residual_bias_proposal, parse_proposal
from .saved_trajectory_diagnostic import (
    OUTCOME_GROUPS,
    _fixed_noise,
    _read_video_frames,
    outcome_group,
    select_exploratory_cases,
)

CANDIDATE_SHA256 = "13c69ed3364158bb405f2cc2ce3b93a3c5eabc24684044e5f683a3e6d537b05e"
OBSERVATION_STEPS = (0, 20, 50, 100, 200)
_MEAN = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
_STD = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)
_ELIGIBLE = re.compile(
    r"^(?:action_out\.(?:0|1)\.(?:weight|bias)"
    r"|blocks\.\d+\.(?:mlp_action\.(?:0|3)|qkv_action|out_action)\.(?:weight|bias))$"
)
BUDGETS = {
    "small": EditBudget(max_changed_parameters=64, max_abs_delta=0.01, max_l2_delta=0.5),
    "wide": EditBudget(max_changed_parameters=256, max_abs_delta=0.05, max_l2_delta=2.0),
}
RANDOM_SEEDS = tuple(range(10))


def _pixels(frame: np.ndarray) -> torch.Tensor:
    crop = np.ascontiguousarray(frame[11:213, 11:213])
    return (torch.from_numpy(crop).permute(2, 0, 1).float() / 255 - _MEAN) / _STD


def _history(encoder_model, frames: dict, step: int, cfg: dict):
    ids = [step] if step == 0 else [step - 1, step]
    encoded = encoder_model.encode(torch.stack([_pixels(frames[i]) for i in ids])).detach()
    z = torch.zeros(int(cfg["history_len"]), int(cfg["z_dim"]))
    pad = torch.zeros(int(cfg["history_len"]), dtype=torch.bool)
    if step == 0:
        z[-1], pad[0] = encoded[-1], True
    else:
        z[:] = encoded
    return z, pad


def _predict(model, bank: dict, rows=None) -> torch.Tensor:
    index = slice(None) if rows is None else rows
    with torch.inference_mode():
        return model.predict_actions(
            bank["z"][index], bank["pad"][index], action_noise=bank["noise"][index]
        )


def build_bank(frozen, candidate, cfg: dict, records: list[dict], panel: Path, per_group: int, seed: int) -> dict:
    selected = select_exploratory_cases(records, per_group=per_group)
    rows = {"z": [], "zc": [], "pad": [], "noise": [], "case": [], "step": [], "group": [], "frozen_success": []}
    for case_number, choice in enumerate(selected):
        index = choice["index"]
        record = records[index]
        directory = panel / "evaluations" / f"{index:03d}_frozen"
        if file_sha256(directory / "trace.npz") != record["frozen"]["trace_sha256"]:
            raise ValueError(f"saved trace hash mismatch for case {index}")
        with np.load(directory / "trace.npz", allow_pickle=False) as trace:
            length = len(trace["actions"])
        steps = [t for t in OBSERVATION_STEPS if t < length]
        wanted = sorted({0, *steps, *(t - 1 for t in steps if t > 0)})
        frames = _read_video_frames(directory / "video.mp4", record["frozen"]["video_sha256"], wanted)
        for step in steps:
            z, pad = _history(frozen, frames, step, cfg)
            zc, _ = _history(candidate, frames, step, cfg)
            rows["z"].append(z), rows["zc"].append(zc), rows["pad"].append(pad)
            rows["noise"].append(_fixed_noise(frozen, torch.device("cpu"), seed + case_number * 1000 + step)[0])
            rows["case"].append(index), rows["step"].append(step), rows["group"].append(choice["group"])
            rows["frozen_success"].append(bool(record["frozen"]["success"]))
    bank = {key: torch.stack(rows[key]) for key in ("z", "zc", "pad", "noise")}
    bank.update(case=np.array(rows["case"]), step=np.array(rows["step"]), group=np.array(rows["group"]),
                frozen_success=np.array(rows["frozen_success"]))
    bank["frozen_action"] = _predict(frozen, bank)
    with torch.inference_mode():
        bank["candidate_action"] = candidate.predict_actions(bank["zc"], bank["pad"], action_noise=bank["noise"])
    # Development/evaluation split by case order within each outcome group.
    rank = {}
    for group in OUTCOME_GROUPS:
        cases = sorted({c for c, g in zip(bank["case"], bank["group"]) if g == group})
        rank.update({c: i for i, c in enumerate(cases)})
    bank["partition"] = np.array(["development" if rank[c] < per_group // 2 else "evaluation" for c in bank["case"]])
    return bank


def _rel(reference: torch.Tensor, other: torch.Tensor) -> np.ndarray:
    delta = (reference - other).flatten(1).norm(dim=1)
    return (delta / reference.flatten(1).norm(dim=1).clamp_min(1e-12)).numpy()


def _perturbed(model, path: str, mode: str, bank: dict, generator_seed: int) -> torch.Tensor:
    module = dict(model.named_modules())[path]
    generator = torch.Generator().manual_seed(generator_seed)

    def hook(_module, _inputs, output):
        if mode == "zero":
            return torch.zeros_like(output)
        noise = torch.randn(output.shape, generator=generator, dtype=output.dtype)
        dims = tuple(range(1, output.ndim))
        scale = output.norm(dim=dims, keepdim=True) / noise.norm(dim=dims, keepdim=True).clamp_min(1e-12)
        return noise * scale

    handle = module.register_forward_hook(hook)
    try:
        return _predict(model, bank)
    finally:
        handle.remove()


def _cluster_bootstrap(values: np.ndarray, cases: np.ndarray, others: np.ndarray, other_cases: np.ndarray,
                       seed: int, replicates: int = 4000) -> list[float]:
    rng = np.random.default_rng(seed)
    unique, other_unique = np.unique(cases), np.unique(other_cases)
    by = {c: values[cases == c].mean() for c in unique}
    other_by = {c: others[other_cases == c].mean() for c in other_unique}
    draws = [
        np.mean([by[c] for c in rng.choice(unique, len(unique))])
        - np.mean([other_by[c] for c in rng.choice(other_unique, len(other_unique))])
        for _ in range(replicates)
    ]
    return [float(np.percentile(draws, 2.5)), float(np.percentile(draws, 97.5))]


def ablation_controls(model, bank: dict, seed: int) -> dict:
    baseline = bank["frozen_action"]
    failing = ~bank["frozen_success"]
    result = {}
    for path in action_component_paths(model):
        zero = _rel(baseline, _perturbed(model, path, "zero", bank, 0))
        randoms = np.mean([_rel(baseline, _perturbed(model, path, "random", bank, 1 + r)) for r in range(3)], axis=0)
        contrast = lambda x: float(x[failing].mean() - x[~failing].mean())
        result[path] = {
            "zero_effect_failure_obs": float(zero[failing].mean()),
            "zero_effect_success_obs": float(zero[~failing].mean()),
            "random_replacement_effect_all": float(randoms.mean()),
            "zero_over_random_ratio": float(zero.mean() / randoms.mean()),
            "zero_failure_minus_success": contrast(zero),
            "zero_failure_minus_success_ci95_case_bootstrap": _cluster_bootstrap(
                zero[failing], bank["case"][failing], zero[~failing], bank["case"][~failing], seed),
            "random_failure_minus_success": contrast(randoms),
            "zero_effect_development_failure_minus_success": float(
                zero[failing & (bank["partition"] == "development")].mean()
                - zero[~failing & (bank["partition"] == "development")].mean()),
        }
    return result


def _eligible(model) -> dict[str, torch.nn.Parameter]:
    return {n: p for n, p in model.named_parameters() if _ELIGIBLE.fullmatch(n)}


def _proposal(proposal_id: str, parameter_values: dict[str, list[tuple[tuple[int, ...], float]]], note: str):
    return parse_proposal({
        "schema_version": 1, "proposal_id": proposal_id, "hypothesis": note,
        "intended_effect": "offline prediction-level movement under a fixed budget",
        "predicted_tradeoffs": "may drift on preserved observations",
        "edits": [{"parameter": name, "operation": "add", "indices": [list(i) for i, _ in items],
                   "values": [v for _, v in items], "rationale": note}
                  for name, items in parameter_values.items()],
    })


def _coordinates(parameters: dict, flat: np.ndarray, signs: np.ndarray, delta: float, names: list[str]):
    sizes = np.array([parameters[n].numel() for n in names])
    offsets = np.concatenate([[0], np.cumsum(sizes)])
    grouped: dict[str, list] = {}
    for position, sign in zip(flat, signs):
        which = int(np.searchsorted(offsets, position, side="right") - 1)
        name = names[which]
        local = np.unravel_index(int(position - offsets[which]), tuple(parameters[name].shape))
        grouped.setdefault(name, []).append((tuple(int(i) for i in local), float(sign) * delta))
    return grouped


def _score(model, bank: dict) -> dict:
    edited = _predict(model, bank)
    frozen, target = bank["frozen_action"], bank["candidate_action"]
    rmse = lambda a, b: ((a - b).flatten(1).square().mean(dim=1)).sqrt().numpy()
    return {"to_target": rmse(edited, target), "to_frozen": rmse(edited, frozen), "baseline_to_target": rmse(frozen, target)}


def _summarize_arm(score: dict, bank: dict, partition: str = "evaluation") -> dict:
    evaluation = bank["partition"] == partition
    failing = ~bank["frozen_success"]
    out = {}
    for label, mask in (("frozen_failure", failing), ("frozen_success", ~failing)):
        m = mask & evaluation
        base = score["baseline_to_target"][m].mean()
        out[label] = {
            "observations": int(m.sum()),
            "target_gain": float(1 - score["to_target"][m].mean() / base),
            "drift_from_frozen_rmse": float(score["to_frozen"][m].mean()),
        }
    out["specificity_gain_failure_minus_success"] = out["frozen_failure"]["target_gain"] - out["frozen_success"]["target_gain"]
    return out


def _paired_ci(score: dict, bank: dict, seed: int) -> list[float]:
    evaluation = bank["partition"] == "evaluation"
    failing = ~bank["frozen_success"]
    gain = 1 - score["to_target"] / np.maximum(score["baseline_to_target"], 1e-12)
    a, b = failing & evaluation, ~failing & evaluation
    return _cluster_bootstrap(gain[a], bank["case"][a], gain[b], bank["case"][b], seed)


def edit_arms(frozen, bank: dict, cfg: dict, checkpoint: Path, config: Path, output: Path,
              ablation: dict, seed: int) -> dict:
    development = bank["partition"] == "development"
    failing = ~bank["frozen_success"]
    dev_fail = np.nonzero(development & failing)[0]
    parameters = _eligible(frozen)
    names = sorted(parameters)
    total = sum(parameters[n].numel() for n in names)

    def evaluate(proposal, budget_name: str, label: str) -> dict:
        path = output / "edited" / f"{budget_name}_{label}.pt"
        manifest = apply_proposal(checkpoint, config, proposal, path, budget=BUDGETS[budget_name])
        model = build_model(cfg)
        model.load_state_dict(load_state_dict(path), strict=True)
        model.eval().requires_grad_(False)
        score = _score(model, bank)
        return {"summary": _summarize_arm(score, bank), "ci95_specificity_case_bootstrap": _paired_ci(score, bank, seed),
                "changed_parameters": manifest["changed_parameter_count"], "delta_l2": manifest["delta_l2"],
                "manifest": str(path) + ".manifest.json"}

    results = {"frozen": {"summary": _summarize_arm(_score(frozen, bank), bank)}}
    # Gradient of the dev target loss for the matched-budget adaptation arms.
    grad_model = build_model(cfg)
    grad_model.load_state_dict(load_state_dict(checkpoint), strict=True)
    grad_model.eval().requires_grad_(False)
    grad_params = _eligible(grad_model)
    for p in grad_params.values():
        p.requires_grad_(True)
    rows = torch.as_tensor(dev_fail)
    prediction = grad_model.predict_actions(bank["z"][rows], bank["pad"][rows], action_noise=bank["noise"][rows])
    torch.nn.functional.mse_loss(prediction, bank["candidate_action"][rows]).backward()
    grads = {n: p.grad.detach().flatten().abs() for n, p in grad_params.items()}
    signed = {n: p.grad.detach().flatten() for n, p in grad_params.items()}

    # Development-only diagnostic: components with the largest failure-vs-success ablation contrast.
    ranked = sorted(ablation, key=lambda c: -ablation[c]["zero_effect_development_failure_minus_success"])
    restricted_components = ranked[:2]
    results["_selected_components"] = restricted_components

    for budget_name, budget in BUDGETS.items():
        k, delta = budget.max_changed_parameters, budget.max_abs_delta
        residuals = (bank["candidate_action"][rows] - bank["frozen_action"][rows]).flatten(0, 1).tolist()
        bias = mean_residual_bias_proposal(residuals, partition="development", max_coordinates=7, max_abs_delta=delta)
        results[f"{budget_name}/bias_calibration"] = evaluate(bias, budget_name, "bias_calibration")

        def gradient_arm(label: str, allowed: list[str]) -> None:
            flat = torch.cat([grads[n] for n in allowed])
            top = torch.topk(flat, min(k, flat.numel())).indices.numpy()
            signs = -torch.sign(torch.cat([signed[n] for n in allowed]))[torch.as_tensor(top)].numpy()
            grouped = _coordinates(parameters, top, signs, delta, allowed)
            results[f"{budget_name}/{label}"] = evaluate(
                _proposal(f"{label}-{budget_name}", grouped, f"top-{k} development gradient coordinates"), budget_name, label)

        gradient_arm("gradient_unrestricted", names)
        allowed = [n for n in names if any(n.startswith(c) for c in restricted_components)]
        gradient_arm("gradient_diagnostic_restricted", allowed)

        rng = np.random.default_rng(seed)
        random_runs = []
        for r in RANDOM_SEEDS:
            flat = rng.choice(total, size=k, replace=False)
            signs = rng.choice([-1.0, 1.0], size=k)
            random_runs.append(evaluate(
                _proposal(f"random-sparse-{budget_name}-{r}", _coordinates(parameters, flat, signs, delta, names),
                          "random sparse coordinates"), budget_name, f"random_sparse_{r}"))
        specificities = [run["summary"]["specificity_gain_failure_minus_success"] for run in random_runs]
        results[f"{budget_name}/random_sparse_null"] = {
            "draws": len(random_runs), "specificity_mean": float(np.mean(specificities)),
            "specificity_min": float(np.min(specificities)), "specificity_max": float(np.max(specificities)),
            "target_gain_failure_mean": float(np.mean([r["summary"]["frozen_failure"]["target_gain"] for r in random_runs])),
            "drift_success_mean": float(np.mean([r["summary"]["frozen_success"]["drift_from_frozen_rmse"] for r in random_runs])),
        }
    return results


def run(checkpoint: Path, config: Path, candidate_checkpoint: Path, panel: Path, output: Path,
        per_group: int = 12, seed: int = 20261105) -> dict:
    if output.exists():
        raise FileExistsError(output)
    if file_sha256(candidate_checkpoint) != CANDIDATE_SHA256:
        raise ValueError("candidate checkpoint hash does not match the paired-confirmation contract")
    completion = json.loads((panel / "completion.json").read_text())
    if completion.get("status") != "complete" or completion.get("records_sha256") != file_sha256(panel / "records.json"):
        raise ValueError("paired panel is incomplete or hash-mismatched")
    records = json.loads((panel / "records.json").read_text())
    cfg = json.loads(config.read_text())

    from lewam.rich_supervision.spatial_residual import build_arm

    source = torch.load(checkpoint, map_location="cpu", weights_only=True)
    frozen = build_model(cfg)
    frozen.load_state_dict(load_state_dict(checkpoint), strict=True)
    frozen.eval().requires_grad_(False)
    candidate, _ = build_arm(cfg, source, mode="pooled", device="cpu")
    payload = torch.load(candidate_checkpoint, map_location="cpu", weights_only=False)
    candidate.load_state_dict(payload["model"], strict=True)
    candidate = candidate.native.eval().requires_grad_(False)

    bank = build_bank(frozen, candidate, cfg, records, panel, per_group, seed)
    ablation = ablation_controls(frozen, bank, seed)
    output.mkdir(parents=True)
    edits = edit_arms(frozen, bank, cfg, checkpoint, config, output, ablation, seed)
    result = {
        "schema_version": 1,
        "status": "complete",
        "interpretation": (
            "exploratory offline prediction-level study on exposed data; the proxy target is the paired candidate "
            "checkpoint's prediction on the same decoded frames and noise, not a verified correct action"
        ),
        "checkpoint_sha256": file_sha256(checkpoint), "config_sha256": file_sha256(config),
        "candidate_sha256": CANDIDATE_SHA256, "panel_records_sha256": file_sha256(panel / "records.json"),
        "observations": int(len(bank["case"])), "cases": int(len(set(bank["case"].tolist()))),
        "observation_steps": list(OBSERVATION_STEPS), "per_group_cases": per_group,
        "partition_counts": {p: int((bank["partition"] == p).sum()) for p in ("development", "evaluation")},
        "closed_loop": False, "simulator_actions": 0, "optimizer_updates": 0, "llm_calls": 0,
        "budgets": {name: vars(b) for name, b in BUDGETS.items()},
        "ablation_controls": ablation, "edit_arms": edits,
    }
    with (output / "results.json").open("x", encoding="utf-8") as file:
        json.dump(result, file, indent=2, sort_keys=True, allow_nan=False)
        file.write("\n")
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("checkpoint", "config", "candidate-checkpoint", "panel", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--per-group", type=int, default=12)
    parser.add_argument("--seed", type=int, default=20261105)
    args = parser.parse_args()
    result = run(args.checkpoint, args.config, args.candidate_checkpoint, args.panel, args.output,
                 per_group=args.per_group, seed=args.seed)
    print(json.dumps({"status": result["status"], "observations": result["observations"],
                      "output": str(args.output.resolve())}, indent=2))


if __name__ == "__main__":
    main()
