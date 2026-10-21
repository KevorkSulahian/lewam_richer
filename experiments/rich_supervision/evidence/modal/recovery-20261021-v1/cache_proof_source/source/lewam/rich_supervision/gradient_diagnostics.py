"""Observe loss gradients without populating or changing optimizer gradients."""
import math
import torch


def gradient_comparison(base, auxiliary, named_parameters, weight, *, projector_prefix="projector."):
    parameters = list(named_parameters)
    tensors = [p for _, p in parameters]
    a = torch.autograd.grad(base, tensors, retain_graph=True, allow_unused=True)
    b = torch.autograd.grad(auxiliary, tensors, retain_graph=True, allow_unused=True)
    result = {}
    for group in ("encoder", "projector"):
        aa = base.detach().new_zeros(())
        bb = aa.clone()
        ab = aa.clone()
        for (name, _), x, y in zip(parameters, a, b):
            if group == "projector" and not name.startswith(projector_prefix):
                continue
            if x is not None:
                aa += x.detach().float().square().sum()
            if y is not None:
                bb += y.detach().float().square().sum()
            if x is not None and y is not None:
                ab += (x.detach().float() * y.detach().float()).sum()
        aa, bb, ab = float(aa), float(bb), float(ab)
        na, nb = math.sqrt(aa), math.sqrt(bb)
        result[group] = {"base_norm": na, "auxiliary_norm": nb,
            "weighted_auxiliary_norm": weight * nb,
            "weighted_ratio": weight * nb / na if na else None,
            "cosine": max(-1., min(1., ab / (na * nb))) if na and nb else None}
    return result
