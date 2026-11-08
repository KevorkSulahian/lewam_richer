"""Checkpoint hashing, model-aware inspection, and bounded sparse edits."""

from __future__ import annotations

from collections import defaultdict
import hashlib
import json
import math
import os
from pathlib import Path
import tempfile
from typing import Any

from .proposals import EditBudget, EditProposal


def sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _tensor_sha256(tensor: Any) -> str:
    import torch

    value = tensor.detach().cpu().contiguous()
    return hashlib.sha256(value.reshape(-1).view(torch.uint8).numpy().tobytes()).hexdigest()


def _exceeds_budget(value: float, limit: float) -> bool:
    return value > limit + max(1e-12, abs(limit) * 1e-6)


def load_state_dict(path: str | Path) -> dict[str, Any]:
    """Load a tensor-only checkpoint through PyTorch's restricted unpickler."""
    import torch

    state = torch.load(path, map_location="cpu", weights_only=True)
    if not isinstance(state, dict) or not state:
        raise ValueError("checkpoint must be a non-empty state_dict")
    for name, tensor in state.items():
        if not isinstance(name, str) or not isinstance(tensor, torch.Tensor):
            raise ValueError("checkpoint must contain only string keys and tensors")
    return state


def inspect_checkpoint(checkpoint_path: str | Path, config_path: str | Path) -> dict[str, Any]:
    """Strictly load a LeWAM checkpoint and report architecture and parameter statistics."""
    import torch

    from lewam.models.lewam import build_model

    checkpoint_path, config_path = Path(checkpoint_path), Path(config_path)
    config = json.loads(config_path.read_text(encoding="utf-8"))
    if not isinstance(config, dict):
        raise ValueError("LeWAM config must be a JSON object")
    model = build_model(config)
    state = load_state_dict(checkpoint_path)
    model.load_state_dict(state, strict=True)

    parameters = dict(model.named_parameters())
    rows = []
    for name, parameter in parameters.items():
        values = parameter.detach().float()
        if not torch.isfinite(values).all():
            raise ValueError(f"non-finite checkpoint parameter: {name}")
        rows.append(
            {
                "name": name,
                "shape": list(parameter.shape),
                "dtype": str(parameter.dtype),
                "numel": parameter.numel(),
                "sha256": _tensor_sha256(parameter),
                "min": values.min().item(),
                "max": values.max().item(),
                "mean": values.mean().item(),
                "std": values.std(unbiased=False).item(),
                "l2_norm": torch.linalg.vector_norm(values).item(),
            }
        )

    return {
        "schema_version": 1,
        "checkpoint": str(checkpoint_path.resolve()),
        "checkpoint_sha256": sha256_file(checkpoint_path),
        "config": str(config_path.resolve()),
        "config_sha256": sha256_file(config_path),
        "architecture": {
            key: config.get(key)
            for key in ("encoder_backbone", "encoder_size", "z_dim", "d_model", "depth", "n_heads",
                        "history_len", "num_actions_pred", "num_states_pred", "action_raw_dim")
            if key in config
        },
        "parameter_count": sum(parameter.numel() for parameter in parameters.values()),
        "parameters": rows,
    }


def _validate_edit_targets(
    state: dict[str, Any], proposal: EditProposal, *, allow_negative_control: bool
) -> None:
    parameters = set(state)
    for edit in proposal.edits:
        if edit.parameter not in parameters:
            raise ValueError(f"parameter does not exist in checkpoint: {edit.parameter}")
        if edit.parameter.startswith("state_out.") and not allow_negative_control:
            raise ValueError("state_out edits require allow_negative_control=True")
        tensor = state[edit.parameter]
        for coordinate in edit.indices:
            if len(coordinate) != tensor.ndim or any(index >= size for index, size in zip(coordinate, tensor.shape)):
                raise ValueError(f"index {coordinate} is out of bounds for {edit.parameter}{tuple(tensor.shape)}")


def apply_proposal(
    checkpoint_path: str | Path,
    config_path: str | Path,
    proposal: EditProposal,
    output_path: str | Path,
    *,
    budget: EditBudget = EditBudget(),
    allow_negative_control: bool = False,
) -> dict[str, Any]:
    """Apply validated coordinate edits to a copied state_dict; never overwrite inputs."""
    import torch

    from lewam.models.lewam import build_model

    checkpoint_path, config_path, output_path = map(Path, (checkpoint_path, config_path, output_path))
    if output_path.resolve() in {checkpoint_path.resolve(), config_path.resolve()}:
        raise ValueError("output must not overwrite the checkpoint or config")
    if output_path.exists():
        raise FileExistsError(output_path)

    state = load_state_dict(checkpoint_path)
    config = json.loads(config_path.read_text(encoding="utf-8"))
    model = build_model(config)
    model.load_state_dict(state, strict=True)
    _validate_edit_targets(state, proposal, allow_negative_control=allow_negative_control)
    parameters = dict(model.named_parameters())
    _validate_edit_targets(parameters, proposal, allow_negative_control=allow_negative_control)
    total_parameters = sum(parameter.numel() for parameter in parameters.values())
    requested_count = sum(len(edit.indices) for edit in proposal.edits)
    if requested_count > budget.max_changed_parameters or requested_count / total_parameters > budget.max_fraction:
        raise ValueError("proposal exceeds changed-parameter budget")

    if proposal.max_modification_budget is not None:
        declared = dict(proposal.max_modification_budget)
        if requested_count > declared["max_changed_parameters"]:
            raise ValueError("proposal exceeds its own declared changed-parameter budget")
    edited = {name: tensor.clone() for name, tensor in state.items()}
    coordinate_rows: dict[str, list[dict[str, Any]]] = defaultdict(list)
    deltas = []
    for edit in proposal.edits:
        tensor = edited[edit.parameter]
        original = state[edit.parameter]
        for coordinate, requested in zip(edit.indices, edit.values):
            current = original[coordinate].item()
            candidate = current + requested if edit.operation == "add" else requested
            delta = candidate - current
            if not math.isfinite(candidate) or not math.isfinite(delta) or _exceeds_budget(
                abs(delta), budget.max_abs_delta
            ):
                raise ValueError(f"edit at {edit.parameter}{coordinate} exceeds finite/magnitude limits")
            value = torch.tensor(candidate, dtype=tensor.dtype)
            if not torch.isfinite(value):
                raise ValueError(f"edit at {edit.parameter}{coordinate} is not finite in checkpoint dtype")
            tensor[coordinate] = value
            actual_value = value.item()
            actual_delta = actual_value - current
            if _exceeds_budget(abs(actual_delta), budget.max_abs_delta):
                raise ValueError(f"edit at {edit.parameter}{coordinate} exceeds magnitude after dtype conversion")
            if actual_delta != 0:
                deltas.append(actual_delta)
            coordinate_rows[edit.parameter].append(
                {"index": list(coordinate), "before": current, "after": actual_value, "delta": actual_delta}
            )
    delta_l2 = math.sqrt(sum(delta * delta for delta in deltas))
    if proposal.max_modification_budget is not None:
        declared = dict(proposal.max_modification_budget)
        if any(abs(d) > declared["max_abs_delta"] for d in deltas) or delta_l2 > declared["max_l2_delta"]:
            raise ValueError("proposal exceeds its own declared magnitude budget")
    if _exceeds_budget(delta_l2, budget.max_l2_delta):
        raise ValueError("proposal exceeds total L2 edit budget")

    changed_count = len(deltas)
    model.load_state_dict(edited, strict=True)
    manifest = {
        "schema_version": 1,
        "proposal_id": proposal.proposal_id,
        "hypothesis": proposal.hypothesis,
        "intended_effect": proposal.intended_effect,
        "predicted_tradeoffs": proposal.predicted_tradeoffs,
        "diagnostic_justification": proposal.diagnostic_justification,
        "declared_max_modification_budget": (
            dict(proposal.max_modification_budget) if proposal.max_modification_budget else None
        ),
        "source_checkpoint": str(checkpoint_path.resolve()),
        "source_checkpoint_sha256": sha256_file(checkpoint_path),
        "config": str(config_path.resolve()),
        "config_sha256": sha256_file(config_path),
        "output_checkpoint": str(output_path.resolve()),
        "requested_coordinate_count": requested_count,
        "changed_parameter_count": changed_count,
        "total_parameter_count": total_parameters,
        "changed_fraction": changed_count / total_parameters,
        "delta_l2": delta_l2,
        "max_abs_delta": max((abs(delta) for delta in deltas), default=0.0),
        "changes": dict(coordinate_rows),
        "parameter_sha256_before_after": {
            name: {"before": _tensor_sha256(state[name]), "after": _tensor_sha256(edited[name])}
            for name, rows in coordinate_rows.items() if any(row["delta"] != 0 for row in rows)
        },
    }

    output_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_path = output_path.with_suffix(output_path.suffix + ".manifest.json")
    temporary_paths = []
    try:
        with tempfile.NamedTemporaryFile(dir=output_path.parent, prefix=f".{output_path.name}.", delete=False) as file:
            checkpoint_tmp = Path(file.name)
        temporary_paths.append(checkpoint_tmp)
        torch.save(edited, checkpoint_tmp)
        manifest["output_checkpoint_sha256"] = sha256_file(checkpoint_tmp)

        with tempfile.NamedTemporaryFile(
            mode="w", encoding="utf-8", dir=output_path.parent,
            prefix=f".{manifest_path.name}.", delete=False
        ) as file:
            manifest_tmp = Path(file.name)
            json.dump(manifest, file, indent=2, sort_keys=True, allow_nan=False)
            file.write("\n")
        temporary_paths.append(manifest_tmp)
        os.link(checkpoint_tmp, output_path)
        try:
            os.link(manifest_tmp, manifest_path)
        except Exception:
            if os.path.samefile(checkpoint_tmp, output_path):
                output_path.unlink()
            raise
    finally:
        for temporary_path in temporary_paths:
            temporary_path.unlink(missing_ok=True)
    return manifest


def compare_action_predictions(
    reference_model: Any,
    candidate_model: Any,
    z_history: Any,
    history_pad: Any,
    action_noise: Any,
    *,
    z_goal: Any = None,
    h_norm: Any = None,
    atol: float = 0.0,
    rtol: float = 0.0,
) -> dict[str, Any]:
    """Compare direct-policy chunks with identical history, goal and flow noise."""
    import torch

    if atol < 0 or rtol < 0:
        raise ValueError("tolerances must be non-negative")
    reference_model.eval()
    candidate_model.eval()
    with torch.inference_mode():
        reference = reference_model.predict_actions(
            z_history, history_pad, z_goal=z_goal, h_norm=h_norm, action_noise=action_noise
        )
        candidate = candidate_model.predict_actions(
            z_history, history_pad, z_goal=z_goal, h_norm=h_norm, action_noise=action_noise
        )
    if reference.shape != candidate.shape:
        raise ValueError(f"action prediction shape mismatch: {reference.shape} != {candidate.shape}")
    if not torch.isfinite(reference).all() or not torch.isfinite(candidate).all():
        raise ValueError("action predictions contain non-finite values")
    difference = (reference - candidate).float()
    return {
        "shape": list(reference.shape),
        "exact": torch.equal(reference, candidate),
        "allclose": torch.allclose(reference, candidate, atol=atol, rtol=rtol),
        "max_abs_difference": difference.abs().max().item(),
        "rmse": torch.sqrt(torch.mean(difference.square())).item(),
    }
