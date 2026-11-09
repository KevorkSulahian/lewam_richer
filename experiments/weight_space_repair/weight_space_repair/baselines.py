"""Development-only random, bias and single-gradient sparse proposals.

The gradient baseline is one projected gradient-sign step on top-|gradient|
coordinates. Coordinate selection, target data and step size are our choices;
they must be locked before a research comparison. No target is inferred from
success labels, and an ordinary-continuation prediction is not an expert action.
"""
from __future__ import annotations

import argparse
from dataclasses import asdict
import json
import math
from pathlib import Path

import numpy as np
import torch

from lewam.models.lewam import build_model
from lewam.rich_supervision.provenance import atomic_json
from .checkpoints import apply_proposal, load_state_dict, sha256_file
from .offline_specificity import _eligible, _coordinates, _proposal
from .proposals import EditBudget, mean_residual_bias_proposal


def make_baselines(model, bank, budget, *, seed, target_description, partition):
    if partition != "development":
        raise ValueError("baseline selection requires development data only")
    if not target_description.strip():
        raise ValueError("explicit target provenance is required")
    keys = ("z", "pad", "noise", "target")
    if any(k not in bank for k in keys) or not len(bank["z"]):
        raise ValueError("nonempty z/pad/noise/target bank required")
    if any(not torch.isfinite(bank[k]).all() for k in keys):
        raise ValueError("non-finite baseline inputs")
    device = next(model.parameters()).device
    data = {k: bank[k].to(device) for k in keys}
    # Evaluation mode freezes encoder BN/dropout; do not mutate source weights or buffers.
    model.eval().requires_grad_(False)
    params = _eligible(model)
    names = sorted(params)
    total = sum(p.numel() for p in model.parameters())
    count = min(budget.max_changed_parameters, int(total * budget.max_fraction),
                sum(p.numel() for p in params.values()))
    if count < 1:
        raise ValueError("coordinate budget permits no changes")
    # Leave two source-dtype ULPs of headroom for add-and-round at saved weights.
    # The strict checkpoint validator remains the final authority on actual deltas.
    margin = max(2 * torch.finfo(p.dtype).eps * float(p.detach().abs().max()) for p in params.values())
    delta = min(budget.max_abs_delta, budget.max_l2_delta / math.sqrt(count)) - margin
    if delta <= 0:
        raise ValueError("edit budget is below source-dtype numerical resolution")
    for p in params.values():
        p.requires_grad_(True)
    try:
        prediction = model.predict_actions(data["z"], data["pad"], action_noise=data["noise"])
        if prediction.shape != data["target"].shape:
            raise ValueError("target shape differs from predicted action chunks")
        loss = torch.nn.functional.mse_loss(prediction, data["target"])
        gradients = torch.autograd.grad(loss, [params[n] for n in names])
        flat = torch.cat([g.detach().flatten().cpu() for g in gradients])
        if not torch.isfinite(flat).all() or not flat.abs().max() > 0:
            raise ValueError("no finite nonzero development gradient")
        top = torch.argsort(flat.abs(), descending=True, stable=True)[:count]
        gradient = _proposal("development-gradient", _coordinates(params, top.numpy(),
            -flat[top].sign().numpy(), delta, names), "one top-coordinate projected gradient-sign step")
        rng = np.random.default_rng(seed)
        coords = rng.choice(len(flat), size=count, replace=False)
        random = _proposal("development-random", _coordinates(params, coords,
            rng.choice([-1., 1.], size=count), delta, names), "random sparse coordinates and signs")
        residual = (data["target"] - prediction.detach()).flatten(0, 1).cpu().tolist()
        bias = mean_residual_bias_proposal(residual, partition=partition,
            max_coordinates=min(count, data["target"].shape[-1]), max_abs_delta=delta)
        return {"B": random, "C": bias, "D": gradient}, dict(
            partition=partition, target_description=target_description, samples=len(data["z"]),
            gradient_evaluations=1, optimizer_updates=0, projected_gradient_steps=1,
            source_loss=float(loss.detach()), seed=seed, budget=asdict(budget),
            float_conversion_margin=margin, requested_coordinate_step=delta,
            matching="B/D share coordinate cap and step magnitude; C uses at most action_dim coordinates",
            limitations="One sparse gradient step, not an exhaustive fine-tuning baseline; target quality is external")
    finally:
        model.requires_grad_(False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("checkpoint", "config", "bank", "bank-manifest", "output"):
        parser.add_argument(f"--{name}", required=True, type=Path)
    parser.add_argument("--seed", required=True, type=int)
    parser.add_argument("--max-coordinates", required=True, type=int)
    parser.add_argument("--max-abs-delta", required=True, type=float)
    parser.add_argument("--max-l2", required=True, type=float)
    a = parser.parse_args()
    torch.set_num_threads(4)
    meta = json.loads(a.bank_manifest.read_text())
    if (meta["partition"] != "development" or meta["bank_sha256"] != sha256_file(a.bank)
            or meta["checkpoint_sha256"] != sha256_file(a.checkpoint)
            or meta["config_sha256"] != sha256_file(a.config)):
        raise ValueError("baseline bank partition or source identity mismatch")
    cfg = json.loads(a.config.read_text())
    model = build_model(cfg)
    model.load_state_dict(load_state_dict(a.checkpoint), strict=True)
    with np.load(a.bank, allow_pickle=False) as z:
        bank = {k: torch.from_numpy(z[k]) for k in ("z", "pad", "noise", "target")}
    budget = EditBudget(max_changed_parameters=a.max_coordinates, max_abs_delta=a.max_abs_delta, max_l2_delta=a.max_l2)
    a.output.mkdir(parents=True, exist_ok=False)
    atomic_json(a.output / "intent.json", dict(bank_manifest=meta, bank_manifest_sha256=sha256_file(a.bank_manifest)))
    try:
        proposals, receipt = make_baselines(model, bank, budget, seed=a.seed,
            target_description=meta["target_description"], partition=meta["partition"])
        for arm, proposal in proposals.items():
            atomic_json(a.output / f"{arm}_proposal.json", {k: v for k, v in asdict(proposal).items() if v is not None})
            apply_proposal(a.checkpoint, a.config, proposal, a.output / f"{arm}.pt", budget=budget)
        atomic_json(a.output / "completion.json", receipt)
    except BaseException as exc:
        atomic_json(a.output / "failure.json", dict(status="incomplete", error=f"{type(exc).__name__}: {exc}"))
        raise


if __name__ == "__main__":
    main()
