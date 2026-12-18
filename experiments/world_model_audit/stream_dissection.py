"""Causal MoT stream dissection: norm-matched perturbations to dynamics vs. policy streams."""

from __future__ import annotations

import copy
from dataclasses import dataclass

import torch
import torch.nn as nn


@dataclass(frozen=True)
class StreamPerturbSummary:
    stream: str
    sigma: float
    seed: int
    n_tensors: int
    n_params: int
    total_base_norm: float
    total_delta_norm: float
    realized_rel_norm: float
    untouched_max_diff: float


def partition_parameter_names(model: nn.Module) -> dict[str, list[str]]:
    """Partition model parameters into encoder, dynamics (state_stream), and policy (action_stream)."""
    groups: dict[str, list[str]] = {"encoder": [], "dynamics": [], "policy": []}
    for name, _ in model.named_parameters():
        group = model.param_group_of(name)
        if group not in groups:
            raise ValueError(f"Unexpected param_group_of({name!r}) = {group!r}")
        groups[group].append(name)
    return groups


def perturb_stream_copy(
    model: nn.Module,
    stream: str,
    sigma: float,
    seed: int = 0,
) -> tuple[nn.Module, StreamPerturbSummary]:
    """Return a deep copy of `model` with exact relative-Frobenius-norm-matched noise on `stream`.

    Every tensor W in `stream` receives Gaussian noise scaled so ||dW||_F / ||W||_F == sigma
    (skipping exact-zero tensors such as AdaLN-zero biases). All other parameters are untouched.
    """
    if stream not in ("dynamics", "policy", "encoder"):
        raise ValueError(f"stream must be 'dynamics', 'policy', or 'encoder'; got {stream!r}")
    if sigma < 0.0:
        raise ValueError(f"sigma must be >= 0; got {sigma}")

    perturbed = copy.deepcopy(model)
    gen = torch.Generator(device="cpu")
    gen.manual_seed(int(seed))

    n_tensors = 0
    n_params = 0
    base_sq = 0.0
    delta_sq = 0.0
    untouched_max_diff = 0.0

    with torch.no_grad():
        for (name, p_orig), (name2, p_new) in zip(model.named_parameters(), perturbed.named_parameters()):
            assert name == name2
            group = model.param_group_of(name)
            if group != stream or sigma == 0.0:
                diff = float((p_new - p_orig).abs().max().item()) if p_orig.numel() > 0 else 0.0
                untouched_max_diff = max(untouched_max_diff, diff)
                continue

            base_norm = float(p_orig.detach().float().norm().item())
            if base_norm == 0.0 or p_orig.numel() == 0:
                continue

            noise_cpu = torch.randn(p_orig.shape, generator=gen, dtype=torch.float32)
            noise_norm = float(noise_cpu.norm().item())
            if noise_norm == 0.0:
                continue
            delta = (noise_cpu * (sigma * base_norm / noise_norm)).to(device=p_new.device, dtype=p_new.dtype)
            p_new.add_(delta)

            n_tensors += 1
            n_params += p_orig.numel()
            base_sq += base_norm * base_norm
            realized_d = float((p_new.detach().float() - p_orig.detach().float()).norm().item())
            delta_sq += realized_d * realized_d

    total_base = base_sq ** 0.5
    total_delta = delta_sq ** 0.5
    rel = total_delta / total_base if total_base > 0 else 0.0
    summary = StreamPerturbSummary(
        stream=stream,
        sigma=float(sigma),
        seed=int(seed),
        n_tensors=n_tensors,
        n_params=n_params,
        total_base_norm=total_base,
        total_delta_norm=total_delta,
        realized_rel_norm=rel,
        untouched_max_diff=untouched_max_diff,
    )
    return perturbed, summary
