"""Provenance-backed failure bundles for offline prompt review; never calls an LLM."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from lewam.rich_supervision.provenance import atomic_json
from .checkpoints import load_state_dict, sha256_file
from .llm_harness import build_prompt
from .proposals import EditBudget
from .offline_specificity import _ELIGIBLE


def check_hash(path, expected):
    if sha256_file(path) != expected:
        raise ValueError(f"evidence hash mismatch: {path}")


def evidence_prompts(bundle, budget):
    """Confirmation content is rejected before prompt construction."""
    if bundle["partition"] not in {"discovery", "development", "exposed_exploratory"}:
        raise ValueError("confirmation evidence cannot be passed to the proposer")
    common = {k: v for k, v in bundle.items() if k != "diagnostics"}
    summary = json.dumps(common, sort_keys=True, allow_nan=False)
    diagnostics = json.dumps(bundle["diagnostics"], sort_keys=True, allow_nan=False)
    return {arm: build_prompt(arm, budget, bundle["parameter_shapes"], summary,
                             diagnostics if arm == "diagnostic" else None)
            for arm in ("plain", "diagnostic")}


def build_saved_bundle(checkpoint, config, panel, audit, case_index, output, *, budget, activation):
    """Use an already exposed same-start pair: frozen failure, continuation success.

    The counterpart is behavioral evidence, not an expert label or a causal
    isolation. Saved-video frames are explicitly lossy; exact native observations
    and flow noise were not recorded in this historical panel.
    """
    panel, audit, output = map(Path, (panel, audit, output))
    if output.exists():
        raise FileExistsError(output)
    done = json.loads((panel / "completion.json").read_text())
    if done["status"] != "complete":
        raise ValueError("incomplete panel")
    check_hash(panel / "records.json", done["records_sha256"])
    audit_done = json.loads((audit / "completion.json").read_text())
    if audit_done["status"] != "complete":
        raise ValueError("incomplete failure audit")
    check_hash(audit / "rollouts.json", audit_done["hashes"]["rollouts.json"])
    design = json.loads((audit / "design.json").read_text())
    check_hash(panel / "records.json", design["fresh_records_sha256"])
    records = json.loads((panel / "records.json").read_text())
    record = next(r for r in records if r["index"] == case_index)
    if record["frozen"]["success"] or not record["candidate"]["success"]:
        raise ValueError("choose an exposed frozen-failure/continuation-success pair")
    audit_rows = json.loads((audit / "rollouts.json").read_text())
    pair = []
    for arm in ("frozen", "candidate"):
        directory = panel / "evaluations" / f"{case_index:03d}_{arm}"
        for filename, key in (("trace.npz", "trace_sha256"), ("video.mp4", "video_sha256")):
            check_hash(directory / filename, record[arm][key])
        stage = next(r for r in audit_rows if r["index"] == case_index and r["arm"] == arm)
        with np.load(directory / "trace.npz", allow_pickle=False) as trace:
            actions = trace["actions"]
            if len(actions) != stage["steps"] or stage["success"] != record[arm]["success"]:
                raise ValueError("audit outcome/length mismatch")
            samples = np.unique(np.linspace(0, len(actions)-1, 6, dtype=int))
            pair.append(dict(arm=arm, observed_failure_stage=stage["category"], success=stage["success"],
                steps=stage["steps"], stage_counts=stage["stages"], max_raise_cm=stage["max_raise_cm"],
                terminal_geometry=stage["terminal_geometry"],
                executed_action_samples=[dict(step=int(i), value=actions[i].tolist()) for i in samples],
                mean_executed_action=actions.mean(axis=0).tolist(),
                trace=str((directory / "trace.npz").resolve()), trace_sha256=record[arm]["trace_sha256"],
                video=str((directory / "video.mp4").resolve()), video_sha256=record[arm]["video_sha256"]))
    cfg = json.loads(Path(config).read_text())
    # Link source identity to the historical panel's locked contract.
    contract = json.loads((panel / "authorization.json").read_text())["contract"]
    expected = contract["hashes"]
    source_hash = sha256_file(checkpoint); config_hash = sha256_file(config)
    if source_hash not in expected.values() or config_hash not in expected.values():
        raise ValueError("checkpoint/config not in historical panel contract")
    state = load_state_dict(checkpoint)
    shapes, weights = {}, {}
    for name, tensor in state.items():
        if not _ELIGIBLE.fullmatch(name):
            continue
        shapes[name] = list(tensor.shape)
        flat = tensor.flatten().float()
        # Deterministic compact selection, independent of outcome or gradients.
        indices = torch.argsort(flat.abs(), descending=True, stable=True)[:8]
        weights[name] = dict(mean=flat.mean().item(), std=flat.std(unbiased=False).item(),
            selection="largest absolute entries, stable index tie-break; at most 8 per tensor",
            entries=[dict(index=list(np.unravel_index(int(i), tensor.shape)), value=float(flat[i])) for i in indices])
    # Convert NumPy integer coordinates to strict JSON integers.
    for row in weights.values():
        for entry in row["entries"]:
            entry["index"] = [int(i) for i in entry["index"]]
    bundle = dict(schema_version=1, partition="exposed_exploratory", case_index=case_index,
        source_checkpoint_sha256=source_hash, config_sha256=config_hash,
        evidence_sources={"records": sha256_file(panel / "records.json"),
                          "failure_audit": sha256_file(audit / "rollouts.json")},
        architecture={k: cfg.get(k) for k in ("d_model", "depth", "n_heads", "history_len", "history_stride",
                      "num_actions_pred", "n_flow_steps", "action_head", "goal_type")},
        execution=dict(crop="11:213", normalization="ImageNet RGB; checkpoint action z-score",
                       frameskip=5, execute_prefix=2, image_only_deployment=True,
                       action_mean=cfg["action_mean"], action_std=cfg["action_std"]),
        action_semantics="robosuite OSC command: xyz translation, xyz rotation, gripper; not physical displacement",
        direct_path="encoder -> history -> action-stream flow integration -> action unnormalization/clipping; state_out is not fed back",
        pair=pair, parameter_shapes=shapes, compact_weights=weights,
        diagnostics=dict(status="No failure-specific causal mechanism established",
                         evidence="Historical native simulator stage audit; descriptive, no causal intervention",
                         privileged_state_use="diagnosis only; not deployment input"),
        limitations=["Previously exposed outcomes; exploratory evidence only",
            "Same initialization but different policy weights and visited states; no isolated causal contrast",
            "Continuation counterpart is not an expert and did not improve overall success",
            "Historical RGB available only as lossy H.264; exact RGB/history/noise unavailable",
            "Stage thresholds are inherited descriptive rules, not root causes",
            "Compact weights omit most tensors/entries; do not infer a mechanism from scales alone"],
        protocol_choices="our choice, unfrozen: pair selection, compact weight selection and edit budgets")
    activation = Path(activation)
    captured = json.loads(activation.read_text())
    if (captured["status"] != "complete" or captured["checkpoint_sha256"] != source_hash
            or captured["config_sha256"] != config_hash
            or captured["panel_records_sha256"] != sha256_file(panel / "records.json")):
        raise ValueError("activation evidence provenance mismatch")
    selected = next(r for r in captured["rows"] if r["case_index"] == case_index)
    if selected["frozen_trace_sha256"] != record["frozen"]["trace_sha256"]:
        raise ValueError("activation trace mismatch")
    bundle["diagnostics"]["activation_artifact_sha256"] = sha256_file(activation)
    bundle["diagnostics"]["input_provenance"] = captured["input_provenance"]
    bundle["diagnostics"]["observations"] = [dict(
        observation_step=o["observation_step"], history_frame_indices=o["history_frame_indices"],
        video_frame_sha256=o["video_frame_sha256"],
        baseline_activation_rms_by_flow_call={name: [r["rms"] for r in calls]
            for name, calls in o["baseline_action_activation"].items()},
        zero_ablation_action_effects={name: value["effect"] for name, value in o["ablations"].items()},
        state_out_negative_control=o["state_out_negative_control"])
        for o in selected["observations"]]
    output.mkdir(parents=True, exist_ok=False)
    atomic_json(output / "bundle.json", bundle)
    for arm, prompt in evidence_prompts(bundle, budget).items():
        (output / f"{arm}_prompt.txt").write_text(prompt)
    receipt = dict(status="complete", llm_calls=0, simulator_actions=0,
                   files={p.name: sha256_file(p) for p in sorted(output.iterdir())})
    atomic_json(output / "completion.json", receipt)
    return receipt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("checkpoint", "config", "panel", "audit", "output", "activation"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--case-index", type=int, required=True)
    parser.add_argument("--max-coordinates", type=int, required=True)
    parser.add_argument("--max-abs-delta", type=float, required=True)
    parser.add_argument("--max-l2", type=float, required=True)
    a = parser.parse_args()
    budget = EditBudget(max_changed_parameters=a.max_coordinates, max_abs_delta=a.max_abs_delta, max_l2_delta=a.max_l2)
    print(json.dumps(build_saved_bundle(a.checkpoint, a.config, a.panel, a.audit, a.case_index, a.output,
                                      budget=budget, activation=a.activation), indent=2))


if __name__ == "__main__":
    main()
