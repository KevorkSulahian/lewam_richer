"""Build counterbalanced, tool-free LLM prompts from verified original/rich runs.

This command never invokes an LLM. It refuses incomplete/mismatched evidence.
Observation sampling and edit budgets are caller choices, not promotion gates.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from lewam.eval.policy import history_steps
from lewam.models.lewam import build_model
from lewam.rich_supervision.provenance import atomic_json
from lewam.train.utils import _IMG_MEAN, _IMG_STD
from .activation_interventions import action_component_paths, compare_component_ablations, compare_state_output_negative_control
from .checkpoints import load_state_dict, sha256_file
from .discovery_viewer import load_verified
from .llm_harness import build_prompt
from .native import configure
from .offline_specificity import _eligible
from .proposals import EditBudget
from .rich_comparison import paired_counts, RICH_SHA, ORIGINAL_SHA
from .lineage import validate_rich_lineage


def encode_history(model, rgb, step, cfg):
    """Encode identical pixels independently for each model, never reuse source latents."""
    ids = [s for s in history_steps(step, cfg["history_len"], cfg["history_stride"]) if s >= 0]
    pixels = torch.from_numpy(np.ascontiguousarray(rgb[ids, 11:213, 11:213])).permute(0, 3, 1, 2)
    device = next(model.parameters()).device
    pixels = pixels.to(device).float()/255
    with torch.inference_mode():
        encoded = model.encode((pixels-_IMG_MEAN.to(device))/_IMG_STD.to(device))
    z = torch.zeros(1, cfg["history_len"], cfg["z_dim"], device=device)
    pad = torch.ones(1, cfg["history_len"], dtype=torch.bool, device=device)
    z[0, -len(ids):] = encoded; pad[0, -len(ids):] = False
    return z, pad


def counterbalanced_prompts(evidence, budget):
    """Same content budgets, labels swapped in a second ordering; no training-origin cue."""
    if evidence["partition"] != "discovery" or set(evidence["models"]) != {"original", "rich"}:
        raise ValueError("complete discovery evidence for both models is required")
    prompts = {}
    for order, mapping in (("order_1", {"X": "original", "Y": "rich"}),
                           ("order_2", {"X": "rich", "Y": "original"})):
        for label, identity in mapping.items():
            model = evidence["models"][identity]
            common = json.dumps(dict(network_label=label, partition="discovery",
                task=evidence.get("task", "Square nut assembly: grasp and lift the nut, align it with the peg, lower, release and retreat. Native success requires placement and hand retreat."),
                architecture=evidence["architecture"], limitations=evidence["limitations"],
                execution=evidence.get("execution", {}),
                self_trajectory_slot=model["self_trajectory_slot"],
                observations=model["observations"], compact_weights=model["compact_weights"]), sort_keys=True)
            for arm in ("plain", "diagnostic"):
                prompts[f"{order}_{label}_{arm}"] = build_prompt(arm, budget, model["shapes"], common,
                    json.dumps(model["diagnostics"], sort_keys=True) if arm == "diagnostic" else None)
    return prompts


def prepare(original_run, rich_run, original_checkpoint, rich_checkpoint, config, output, budget):
    original_run, rich_run, output = map(Path, (original_run, rich_run, output))
    # All availability/provenance gates precede creating a deliverable directory.
    rich_contract = json.loads((rich_run / "intent.json").read_text())["contract"]
    validate_rich_lineage(rich_contract)
    rich_sha = rich_contract["hashes"][rich_contract["checkpoint"]]
    if sha256_file(original_checkpoint) != ORIGINAL_SHA or sha256_file(rich_checkpoint) != rich_sha:
        raise ValueError("LLM preparation requires the explicitly selected original and rich checkpoints")
    _, original_rows = load_verified(original_run); _, rich_rows = load_verified(rich_run)
    pairs = paired_counts(original_rows, rich_rows)
    for run in (original_run, rich_run):
        source_contract = json.loads((run / "intent.json").read_text())["contract"]
        if sha256_file(config) != source_contract["hashes"][source_contract["config"]]:
            raise ValueError("LLM config differs from the recorded rollout configuration")
    cfg = json.loads(Path(config).read_text())
    models = {}
    for identity, checkpoint in (("original", original_checkpoint), ("rich", rich_checkpoint)):
        model = build_model(cfg).cuda().eval().requires_grad_(False)
        model.load_state_dict(load_state_dict(checkpoint), strict=True); models[identity] = model
    output.mkdir(parents=True, exist_ok=False)
    atomic_json(output / "intent.json", dict(partition="discovery", paired_counts=pairs,
        budget=vars(budget), sampling="first/middle/last actual replans in each of both policies' trajectories",
        llm_calls=0, policy_updates=0, simulator_actions=0))
    evidence = dict(partition="discovery",
        task="Square nut assembly: grasp and lift the nut, align its hole with the square peg, lower, release and retreat. Native success requires placement and hand retreat. Deployment observes agent-view RGB only.",
        architecture={k: cfg.get(k) for k in
        ("history_len", "history_stride", "z_dim", "depth", "n_heads", "num_actions_pred", "n_flow_steps",
         "encoder_backbone", "encoder_size", "d_model", "proj_hidden", "action_raw_dim", "num_states_pred",
         "action_head", "state_head", "goal_type")},
        execution=dict(action_mean=cfg["action_mean"], action_std=cfg["action_std"], crop="RGB 11:213, ImageNet normalized",
            chunk_units="z-scored action commands; unnormalize using mean/std, clip to [-1,1], execute first2",
            dimensions="OSC xyz translation, xyz rotation, gripper; commands are not physical displacement",
            control_timing="20Hz actions; two executed actions per replan; history stride one action; frameskip5 future target spacing",
            direct_path="state_out is not fed back into direct predict_actions; encoder and action stream determine commands"),
        limitations=["Small, exposed discovery panel; not confirmation or repair evidence",
            "Matched snapshots use identical RGB/noise but each model's own encoder",
            "Snapshots from each policy's visited states are supplied symmetrically as trajectory slots 0 and 1",
            "Zero ablation changes predictions; it does not establish beneficial control or failure specificity",
            "Native state/geometry is diagnostic context only, not deployment input; encoder and downstream changes are not isolated here",
            "Activation RMS and module-zero effects are supplied; attention maps are not",
            "No norm-matched random control or corrective activation intervention has been run in this preparation",
            "Proposed diagnoses require independent causal tests; compact weights omit most entries"], models={})
    for slot, (identity, model) in enumerate(models.items()):
        eligible = _eligible(model); weights = {}
        for name, p in eligible.items():
            flat = p.detach().flatten().float().cpu()
            ids = torch.argsort(flat.abs(), descending=True, stable=True)[:8]
            weights[name] = dict(shape=list(p.shape), mean=float(flat.mean()),
                entries=[dict(index=[int(v) for v in np.unravel_index(int(i), p.shape)], value=float(flat[i])) for i in ids])
        evidence["models"][identity] = dict(shapes={n: list(p.shape) for n, p in eligible.items()},
            compact_weights=weights, self_trajectory_slot=slot, observations=[], diagnostics=[])
    try:
        for slot, (run, records) in enumerate(((original_run, original_rows), (rich_run, rich_rows))):
            for row in records:
                directory = run / "episodes" / f"{row['index']:03d}"
                with np.load(directory / "trace.npz") as trace, np.load(directory / "stages.npz") as stages:
                    for i in np.unique(np.linspace(0, len(trace["replan_step"])-1, 3, dtype=int)):
                        step = int(trace["replan_step"][i])
                        for identity, model in models.items():
                            z, pad = encode_history(model, trace["rgb"], step, cfg)
                            noise = torch.from_numpy(trace["noise"][i:i+1]).to(z.device)
                            with torch.inference_mode():
                                chunk = model.predict_actions(z, pad, action_noise=noise)
                            result = compare_component_ablations(model, action_component_paths(model), z, pad, noise)
                            negative = compare_state_output_negative_control(model, z, pad, noise)
                            common = dict(case_index=row["index"], trajectory_slot=slot, step=step,
                                trajectory_outcome=row["success"], trajectory_failure_category=row["category"],
                                observed_stage_before_action=str(stages["stage"][step-1]) if step else "initial",
                                geometry_before_action=stages["geometry"][step-1].tolist() if step else None,
                                geometry_units="nut-to-peg XYZ/eef-to-nut XYZ in meters; tilt and symmetry-aware yaw in degrees",
                                encoded_history_rms=float(z.square().mean().sqrt()),
                                action_chunk=chunk.cpu().tolist(), input_trace_sha256=row["trace_sha256"])
                            # The supplied outcome belongs to the trajectory slot, not automatically to both models.
                            common["outcome_scope"] = "trajectory-generating policy only; matched-input prediction is not a rollout outcome"
                            evidence["models"][identity]["observations"].append(common)
                            evidence["models"][identity]["diagnostics"].append(dict(case_index=row["index"],
                                trajectory_slot=slot, step=step,
                                baseline_rms_by_module={n: float(np.mean([v["rms"] for v in calls]))
                                    for n, calls in result["baseline_action_activation"].items()},
                                zero_ablation_effects={n: {k: v["effect"][k] for k in ("relative_l2", "rmse", "max_abs_difference")}
                                    for n, v in result["ablations"].items()},
                                state_out_negative_control=negative))
        atomic_json(output / "evidence.json", evidence)
        atomic_json(output / "model_identity_key.json", dict(original=dict(checkpoint_sha256=ORIGINAL_SHA),
            rich=dict(checkpoint_sha256=rich_sha, identity=rich_contract["checkpoint_identity"], passes=5),
            order_1=dict(X="original", Y="rich"), order_2=dict(X="rich", Y="original")))
        for name, prompt in counterbalanced_prompts(evidence, budget).items():
            (output / f"{name}.txt").write_text(prompt)
        receipt = dict(status="prepared_not_invoked", llm_calls=0, simulator_actions=0, policy_updates=0,
            files={p.name: sha256_file(p) for p in output.iterdir() if p.is_file()})
        atomic_json(output / "completion.json", receipt); return receipt
    except BaseException as exc:
        atomic_json(output / "failure.json", dict(status="incomplete", error=f"{type(exc).__name__}: {exc}")); raise


if __name__ == "__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("original-run", "rich-run", "original-checkpoint", "rich-checkpoint", "config", "output"):
        p.add_argument(f"--{name}", type=Path, required=True)
    p.add_argument("--max-coordinates", type=int, required=True)
    p.add_argument("--max-abs-delta", type=float, required=True)
    p.add_argument("--max-l2", type=float, required=True)
    a=p.parse_args(); configure()
    budget=EditBudget(max_changed_parameters=a.max_coordinates, max_abs_delta=a.max_abs_delta, max_l2_delta=a.max_l2)
    print(json.dumps(prepare(a.original_run, a.rich_run, a.original_checkpoint, a.rich_checkpoint,
        a.config, a.output, budget), indent=2))
