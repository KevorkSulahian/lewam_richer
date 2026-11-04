"""Capture action-stream activations and run matched fixed-noise ablations."""

from __future__ import annotations

from contextlib import contextmanager
import re
from typing import Any, Iterator


_COMPONENT = re.compile(r"^blocks\.(\d+)\.(qkv_action|out_action|mlp_action)$")


def action_component_paths(model: Any) -> list[str]:
    """Return concrete action-stream component paths in model order."""
    return [
        name for name, _ in model.named_modules()
        if _COMPONENT.fullmatch(name)
    ]


def _validate_paths(model: Any, paths: list[str]) -> dict[str, Any]:
    if not paths or len(paths) != len(set(paths)):
        raise ValueError("component paths must be non-empty and unique")
    modules = dict(model.named_modules())
    resolved = {}
    for path in paths:
        if not _COMPONENT.fullmatch(path):
            raise ValueError(f"component is not an allowed action-stream module: {path}")
        if path not in modules:
            raise ValueError(f"component does not exist in model: {path}")
        resolved[path] = modules[path]
    return resolved


def _summary(tensor: Any) -> dict[str, Any]:
    import torch

    if not torch.is_tensor(tensor) or not torch.isfinite(tensor).all():
        raise ValueError("captured component output must be a finite tensor")
    value = tensor.detach().float()
    return {
        "shape": list(value.shape),
        "calls": 1,
        "mean": value.mean().item(),
        "mean_abs": value.abs().mean().item(),
        "rms": torch.sqrt(torch.mean(value.square())).item(),
        "l2_norm": torch.linalg.vector_norm(value).item(),
    }


@contextmanager
def capture_action_activations(model: Any, paths: list[str] | None = None) -> Iterator[dict[str, list[dict]]]:
    """Capture module outputs for every fixed-noise flow evaluation; always remove hooks."""
    selected = action_component_paths(model) if paths is None else paths
    modules = _validate_paths(model, selected)
    captured: dict[str, list[dict]] = {path: [] for path in selected}
    handles = []
    try:
        for path, module in modules.items():
            def save(_module: Any, _inputs: tuple, output: Any, *, name: str = path) -> None:
                captured[name].append(_summary(output))
            handles.append(module.register_forward_hook(save))
        yield captured
    finally:
        for handle in handles:
            handle.remove()


def _predict(model: Any, z_history: Any, history_pad: Any, action_noise: Any,
             z_goal: Any, h_norm: Any) -> Any:
    import torch

    with torch.inference_mode():
        return model.predict_actions(
            z_history,
            history_pad,
            z_goal=z_goal,
            h_norm=h_norm,
            action_noise=action_noise,
        )


def _difference(reference: Any, candidate: Any) -> dict[str, Any]:
    import torch

    if reference.shape != candidate.shape:
        raise ValueError(f"action prediction shape mismatch: {reference.shape} != {candidate.shape}")
    if not torch.isfinite(reference).all() or not torch.isfinite(candidate).all():
        raise ValueError("action predictions contain non-finite values")
    delta = (reference - candidate).float()
    ref = reference.float()
    denominator = torch.linalg.vector_norm(ref) * torch.linalg.vector_norm(candidate.float())
    cosine = (
        torch.dot(ref.reshape(-1), candidate.float().reshape(-1)) / denominator
        if denominator.item() > 0 else None
    )
    return {
        "shape": list(reference.shape),
        "exact": torch.equal(reference, candidate),
        "max_abs_difference": delta.abs().max().item(),
        "rmse": torch.sqrt(delta.square().mean()).item(),
        "relative_l2": (
            torch.linalg.vector_norm(delta).item()
            / max(torch.linalg.vector_norm(ref).item(), torch.finfo(torch.float32).tiny)
        ),
        "cosine_similarity": cosine.item() if cosine is not None else None,
    }


def compare_component_ablation(
    model: Any,
    component_path: str,
    z_history: Any,
    history_pad: Any,
    action_noise: Any,
    *,
    z_goal: Any = None,
    h_norm: Any = None,
) -> dict[str, Any]:
    """Zero one action-stream module's residual contribution under identical inputs/noise."""
    return compare_component_ablations(
        model, [component_path], z_history, history_pad, action_noise, z_goal=z_goal, h_norm=h_norm
    )["ablations"][component_path]


def compare_component_ablations(
    model: Any,
    component_paths: list[str],
    z_history: Any,
    history_pad: Any,
    action_noise: Any,
    *,
    z_goal: Any = None,
    h_norm: Any = None,
) -> dict[str, Any]:
    """Capture all selected modules once, then ablate each independently on identical inputs."""
    import torch

    modules = _validate_paths(model, component_paths)
    was_training = bool(model.training)
    model.eval()
    try:
        with capture_action_activations(model) as baseline_activations:
            baseline = _predict(model, z_history, history_pad, action_noise, z_goal, h_norm)

        expected_calls = int(getattr(model, "n_flow_steps", 1)) if getattr(model, "action_head", "flow") == "flow" else 1
        ablations = {}
        for component_path, module in modules.items():
            ablated_activations: list[dict] = []

            def intervene(_module: Any, _inputs: tuple, output: Any) -> Any:
                if not torch.is_tensor(output):
                    raise ValueError(f"Cannot ablate non-tensor module output: {component_path}")
                ablated_activations.append(_summary(output))
                return torch.zeros_like(output)

            handle = module.register_forward_hook(intervene)
            try:
                ablated = _predict(model, z_history, history_pad, action_noise, z_goal, h_norm)
            finally:
                handle.remove()
            if len(ablated_activations) != expected_calls:
                raise RuntimeError(
                    f"Expected {expected_calls} calls to {component_path}, observed {len(ablated_activations)}"
                )
            ablations[component_path] = {
                "intervention": "zero_module_output",
                "effect": _difference(baseline, ablated),
                "ablated_component_activation": ablated_activations,
                "call_count": len(ablated_activations),
            }
        return {
            "baseline_action_activation": baseline_activations,
            "ablations": ablations,
        }
    finally:
        model.train(was_training)


def compare_state_output_negative_control(
    model: Any,
    z_history: Any,
    history_pad: Any,
    action_noise: Any,
    *,
    z_goal: Any = None,
    h_norm: Any = None,
) -> dict[str, Any]:
    """Zero decoded state predictions and verify direct action inference is unchanged."""
    module = dict(model.named_modules()).get("state_out")
    if module is None:
        raise ValueError("model has no state_out module for the negative control")
    was_training = bool(model.training)
    model.eval()
    try:
        baseline = _predict(model, z_history, history_pad, action_noise, z_goal, h_norm)
        calls = 0

        def intervene(_module: Any, _inputs: tuple, output: Any) -> Any:
            nonlocal calls
            import torch

            if not torch.is_tensor(output):
                raise ValueError("state_out output must be a tensor")
            calls += 1
            return torch.zeros_like(output)

        handle = module.register_forward_hook(intervene)
        try:
            negative = _predict(model, z_history, history_pad, action_noise, z_goal, h_norm)
        finally:
            handle.remove()
        if calls != int(getattr(model, "n_flow_steps", 1)):
            raise RuntimeError(f"Expected state_out to run once per flow step, observed {calls}")
        return {"effect": _difference(baseline, negative), "call_count": calls}
    finally:
        model.train(was_training)
