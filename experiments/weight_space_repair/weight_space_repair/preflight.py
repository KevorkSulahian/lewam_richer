"""Reproduce the deterministic zero-copy and bounded-edit checkpoint preflight."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import torch

from lewam.models.lewam import build_model

from .checkpoints import apply_proposal, compare_action_predictions, inspect_checkpoint, load_state_dict, sha256_file
from .proposals import EditBudget, parse_proposal


def run_preflight(checkpoint_path: Path, config_path: Path, *, seed: int, bias_delta: float) -> dict:
    config = json.loads(config_path.read_text(encoding="utf-8"))
    report = inspect_checkpoint(checkpoint_path, config_path)
    checkpoint_hash_before = sha256_file(checkpoint_path)
    state = load_state_dict(checkpoint_path)

    source = build_model(config).eval()
    source.load_state_dict(state, strict=True)
    copied = build_model(config).eval()
    copied.load_state_dict(state, strict=True)

    generator = torch.Generator(device="cpu").manual_seed(seed)
    history = torch.randn(
        1, int(config["history_len"]), int(config["z_dim"]), generator=generator, dtype=torch.float32
    )
    history_pad = torch.zeros(1, int(config["history_len"]), dtype=torch.bool)
    action_noise = torch.randn(
        1, int(config["num_actions_pred"]), int(config["action_raw_dim"]),
        generator=generator, dtype=torch.float32
    )

    zero_edit = compare_action_predictions(source, copied, history, history_pad, action_noise)
    if not zero_edit["exact"]:
        raise RuntimeError("identical checkpoint reloads did not reproduce action predictions exactly")

    state_control = build_model(config).eval()
    state_control.load_state_dict(state, strict=True)
    with torch.no_grad():
        state_control.state_out[1].bias[0].add_(bias_delta)
    negative_control = compare_action_predictions(source, state_control, history, history_pad, action_noise)
    if not negative_control["exact"]:
        raise RuntimeError("state_out-only edit changed direct-policy action predictions")

    proposal = parse_proposal({
        "schema_version": 1,
        "proposal_id": "preflight-action-bias",
        "hypothesis": "A small output bias produces a bounded, observable action-flow change.",
        "intended_effect": "Exercise the copied-checkpoint sparse-edit path.",
        "predicted_tradeoffs": "Synthetic latent inputs do not establish closed-loop behavior.",
        "edits": [{
            "parameter": "action_out.1.bias",
            "operation": "add",
            "indices": [[0]],
            "values": [bias_delta],
            "rationale": "Deterministic engineering preflight.",
        }],
    })
    with TemporaryDirectory(prefix="lewam-weight-repair-") as temporary:
        output_path = Path(temporary) / "edited.pt"
        manifest = apply_proposal(
            checkpoint_path,
            config_path,
            proposal,
            output_path,
            budget=EditBudget(
                max_changed_parameters=1,
                max_fraction=1.0,
                max_abs_delta=abs(bias_delta),
                max_l2_delta=abs(bias_delta),
            ),
        )
        edited = build_model(config).eval()
        edited.load_state_dict(load_state_dict(output_path), strict=True)
        edit_effect = compare_action_predictions(source, edited, history, history_pad, action_noise)
        if edit_effect["exact"] or edit_effect["max_abs_difference"] == 0:
            raise RuntimeError("bounded action-output edit had no effect on direct-policy predictions")

    checkpoint_hash_after = sha256_file(checkpoint_path)
    if checkpoint_hash_after != checkpoint_hash_before:
        raise RuntimeError("source checkpoint changed during preflight")
    return {
        "schema_version": 1,
        "synthetic_inputs": True,
        "checkpoint_sha256": report["checkpoint_sha256"],
        "parameter_count": report["parameter_count"],
        "seed": seed,
        "bias_delta": bias_delta,
        "strict_model_load": True,
        "identical_copy_shared_noise": zero_edit,
        "state_out_negative_control_shared_noise": negative_control,
        "bounded_edit_shared_noise": edit_effect,
        "changed_parameter_count": manifest["changed_parameter_count"],
        "source_checkpoint_unchanged": True,
        "simulator_actions": 0,
        "optimizer_updates": 0,
        "scored_rollouts": 0,
        "llm_calls": 0,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=20261104)
    parser.add_argument("--bias-delta", type=float, default=0.005)
    args = parser.parse_args()
    if args.bias_delta == 0:
        parser.error("--bias-delta must be non-zero")
    print(json.dumps(
        run_preflight(args.checkpoint, args.config, seed=args.seed, bias_delta=args.bias_delta),
        indent=2, sort_keys=True, allow_nan=False,
    ))


if __name__ == "__main__":
    main()
