"""Exploratory action-stream activation and fixed-input ablation on saved Square videos."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import statistics

import cv2
import numpy as np
import torch

from lewam.eval.episodes import img_transform
from lewam.models.lewam import build_model
from lewam.rich_supervision.provenance import file_sha256
from lewam.rich_supervision.replay import array_sha256

from .activation_interventions import (
    action_component_paths,
    compare_component_ablations,
    compare_state_output_negative_control,
)
from .checkpoints import load_state_dict


OUTCOME_GROUPS = (
    "frozen_failure_candidate_success",
    "both_failure",
    "frozen_success_candidate_failure",
    "both_success",
)
OBSERVATION_STEPS = (0, 20, 50)


def outcome_group(record: dict) -> str:
    frozen, candidate = bool(record["frozen"]["success"]), bool(record["candidate"]["success"])
    if not frozen and candidate:
        return "frozen_failure_candidate_success"
    if not frozen and not candidate:
        return "both_failure"
    if frozen and not candidate:
        return "frozen_success_candidate_failure"
    return "both_success"


def select_exploratory_cases(records: list[dict], per_group: int = 3) -> list[dict]:
    """Choose the first fixed number of cases per already-known outcome group."""
    if per_group <= 0 or len({record["index"] for record in records}) != len(records):
        raise ValueError("records must have unique indices and per_group must be positive")
    selected = []
    for group in OUTCOME_GROUPS:
        members = sorted((record for record in records if outcome_group(record) == group),
                         key=lambda row: row["index"])
        if len(members) < per_group:
            raise ValueError(f"not enough recorded cases in {group}: need {per_group}, found {len(members)}")
        selected.extend((group, record) for record in members[:per_group])
    return [{"group": group, "index": record["index"]} for group, record in selected]


def _read_video_frames(path: Path, expected_sha256: str, frame_indices: list[int]) -> dict[int, np.ndarray]:
    if file_sha256(path) != expected_sha256:
        raise ValueError(f"saved video hash mismatch: {path}")
    if not frame_indices or min(frame_indices) < 0:
        raise ValueError("video frame indices must be non-empty and non-negative")
    capture = cv2.VideoCapture(str(path))
    if not capture.isOpened():
        raise RuntimeError(f"cannot decode saved video: {path}")
    result = {}
    wanted = set(frame_indices)
    frame_index = 0
    try:
        while frame_index <= max(wanted):
            ok, frame = capture.read()
            if not ok:
                raise ValueError(f"video ended before frame {max(wanted)}: {path}")
            if frame_index in wanted:
                if frame.shape != (224, 224, 3) or frame.dtype != np.uint8:
                    raise ValueError(f"unexpected saved video frame: {frame.shape} {frame.dtype}")
                result[frame_index] = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            frame_index += 1
    finally:
        capture.release()
    return result


def _fixed_noise(model, device: torch.device, seed: int) -> torch.Tensor:
    generator = torch.Generator(device=device)
    generator.manual_seed(seed)
    return model.sample_action_noise(1, device, generator=generator)


def _mean(values: list[float]) -> float | None:
    return statistics.fmean(values) if values else None


def _summarize(rows: list[dict]) -> dict:
    groups = {}
    for group in OUTCOME_GROUPS:
        cases = [row for row in rows if row["group"] == group]
        items = [
            {"case": row, **observation}
            for row in cases
            for observation in row["observations"]
        ]
        component_summary = {}
        for component in sorted({name for row in items for name in row["ablations"]}):
            effects = [row["ablations"][component]["effect"] for row in items]
            activations = [
                call["rms"]
                for row in items
                for call in row["baseline_action_activation"][component]
            ]
            component_summary[component] = {
                "observations": len(effects),
                "mean_baseline_activation_rms": _mean(activations),
                "mean_action_rmse_after_ablation": _mean([effect["rmse"] for effect in effects]),
                "mean_relative_l2_after_ablation": _mean([effect["relative_l2"] for effect in effects]),
                "mean_max_abs_action_change": _mean([effect["max_abs_difference"] for effect in effects]),
                "nonzero_effects": sum(not effect["exact"] for effect in effects),
            }
        groups[group] = {
            "cases": len(cases),
            "observations": len(items),
            "frozen_failures": sum(not row["case"]["frozen_success"] for row in items),
            "frozen_successes": sum(row["case"]["frozen_success"] for row in items),
            "components": component_summary,
            "state_out_exact_controls": sum(row["state_out_negative_control"]["effect"]["exact"] for row in items),
        }
    return groups


def run_diagnostic(
    checkpoint_path: Path,
    config_path: Path,
    panel_dir: Path,
    output_dir: Path,
    *,
    per_group: int = 3,
    seed: int = 20261104,
) -> dict:
    if output_dir.exists():
        raise FileExistsError(output_dir)
    records_path = panel_dir / "records.json"
    completion_path = panel_dir / "completion.json"
    completion = json.loads(completion_path.read_text(encoding="utf-8"))
    records_hash = file_sha256(records_path)
    if completion.get("status") != "complete" or completion.get("records_sha256") != records_hash:
        raise ValueError("paired panel is incomplete or its records hash does not match completion")
    records = json.loads(records_path.read_text(encoding="utf-8"))
    if not isinstance(records, list) or len(records) != 200:
        raise ValueError("expected the completed, already-exposed 200-case panel")
    selected = select_exploratory_cases(records, per_group=per_group)

    model_config = json.loads(config_path.read_text(encoding="utf-8"))
    model = build_model(model_config)
    state_dict = load_state_dict(checkpoint_path)
    model.load_state_dict(state_dict, strict=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device).eval().requires_grad_(False)
    components = action_component_paths(model)
    expected_components = int(model_config["depth"]) * 3
    if len(components) != expected_components:
        raise RuntimeError(f"expected {expected_components} action components, found {len(components)}")
    transform = img_transform(224)

    rows = []
    for case_number, choice in enumerate(selected):
        index, group = choice["index"], choice["group"]
        record = records[index]
        trace_path = panel_dir / "evaluations" / f"{index:03d}_frozen" / "trace.npz"
        video_path = panel_dir / "evaluations" / f"{index:03d}_frozen" / "video.mp4"
        if file_sha256(trace_path) != record["frozen"]["trace_sha256"]:
            raise ValueError(f"saved trace hash mismatch: {trace_path}")
        with np.load(trace_path, allow_pickle=False) as trace:
            actions = trace["actions"]
            states = trace["states"]
        if len(actions) != record["frozen"]["steps"] or len(states) != len(actions):
            raise ValueError(f"saved trajectory length mismatch for case {index}")

        per_case_frames = []
        video_hash = record["frozen"]["video_sha256"]
        for observation_step in OBSERVATION_STEPS:
            if observation_step >= len(actions):
                raise ValueError(f"selected observation exceeds trajectory length for case {index}")
            stride = int(model_config.get("history_stride", 1))
            frame_ids = [observation_step] if observation_step == 0 else [observation_step - stride, observation_step]
            frames = _read_video_frames(video_path, video_hash, frame_ids)
            images = [
                transform(torch.from_numpy(frames[frame_id]).permute(2, 0, 1).contiguous()).to(device)
                for frame_id in frame_ids
            ]
            encoded = model.encode(torch.stack(images)).detach()
            z_history = torch.zeros(
                (1, int(model_config["history_len"]), int(model_config["z_dim"])),
                dtype=encoded.dtype,
                device=device,
            )
            history_pad = torch.zeros((1, int(model_config["history_len"])), dtype=torch.bool, device=device)
            if observation_step == 0:
                z_history[:, -1] = encoded[-1]
                history_pad[:, 0] = True
            else:
                if len(frame_ids) != int(model_config["history_len"]):
                    raise ValueError("saved observation history does not match checkpoint history length")
                z_history[0] = encoded

            action_noise = _fixed_noise(model, device, seed + case_number * 1000 + observation_step)
            captured = compare_component_ablations(
                model, components, z_history, history_pad, action_noise
            )
            negative_control = compare_state_output_negative_control(
                model, z_history, history_pad, action_noise
            )
            if not negative_control["effect"]["exact"]:
                raise RuntimeError(f"state_out negative control changed direct actions for case {index}")
            per_case_frames.append({
                "observation_step": observation_step,
                "history_frame_indices": frame_ids,
                "video_frame_sha256": {str(frame_id): array_sha256(frames[frame_id]) for frame_id in frame_ids},
                "baseline_action_activation": captured["baseline_action_activation"],
                "ablations": captured["ablations"],
                "state_out_negative_control": negative_control,
            })
        rows.append({
            "case_index": index,
            "group": group,
            "frozen_success": bool(record["frozen"]["success"]),
            "candidate_success": bool(record["candidate"]["success"]),
            "frozen_trace_sha256": record["frozen"]["trace_sha256"],
            "frozen_video_sha256": video_hash,
            "observations": per_case_frames,
        })

    result = {
        "schema_version": 1,
        "status": "complete",
        "interpretation": "exploratory fixed-input intervention on exposed confirmation data",
        "checkpoint_sha256": file_sha256(checkpoint_path),
        "config_sha256": file_sha256(config_path),
        "panel_records_sha256": records_hash,
        "panel_completion_sha256": file_sha256(completion_path),
        "selected_cases": selected,
        "case_count": len(selected),
        "observation_steps": list(OBSERVATION_STEPS),
        "observations_per_case": len(OBSERVATION_STEPS),
        "action_components": components,
        "component_intervention": "zero module output, individually, at each action-flow evaluation",
        "fixed_noise_seed_base": seed,
        "device": str(device),
        "input_provenance": "hash-verified decoded H.264 frames from saved frozen-policy videos; lossy RGB",
        "outcomes": "previously exposed, outcome-conditioned case selection; not confirmation",
        "closed_loop": False,
        "simulator_actions": 0,
        "optimizer_updates": 0,
        "llm_calls": 0,
        "rows": rows,
        "summary": _summarize(rows),
    }

    output_dir.mkdir(parents=True, exist_ok=False)
    result_path = output_dir / "results.json"
    with result_path.open("x", encoding="utf-8") as file:
        json.dump(result, file, indent=2, sort_keys=True, allow_nan=False)
        file.write("\n")
    with (output_dir / "input_hashes.json").open("x", encoding="utf-8") as file:
        json.dump({
            "checkpoint_sha256": result["checkpoint_sha256"],
            "config_sha256": result["config_sha256"],
            "panel_records_sha256": records_hash,
            "panel_completion_sha256": result["panel_completion_sha256"],
            "selected_cases": selected,
            "saved_trace_video_sha256": [
                {"index": row["case_index"], "trace": row["frozen_trace_sha256"], "video": row["frozen_video_sha256"]}
                for row in rows
            ],
        }, file, indent=2, sort_keys=True)
        file.write("\n")
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--panel", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--per-group", type=int, default=3)
    parser.add_argument("--seed", type=int, default=20261104)
    args = parser.parse_args()
    result = run_diagnostic(
        args.checkpoint, args.config, args.panel, args.output, per_group=args.per_group, seed=args.seed
    )
    print(json.dumps({
        "status": result["status"],
        "case_count": result["case_count"],
        "observation_count": result["case_count"] * result["observations_per_case"],
        "groups": {
            group: {
                "observations": detail["observations"],
                "state_out_exact_controls": detail["state_out_exact_controls"],
                "components": {
                    component: values["mean_relative_l2_after_ablation"]
                    for component, values in detail["components"].items()
                },
            }
            for group, detail in result["summary"].items()
        },
        "output": str(args.output.resolve()),
    }, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
