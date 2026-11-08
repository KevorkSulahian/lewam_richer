"""Directional candidates in PyTorch [output,input] convention; no inference."""
from __future__ import annotations

import math
import torch


def directional_edit(weight, direction, strength, *, space="output", selected=None):
    """W' = W-alpha*u*(u^T W) on selected columns, or its input-space analogue.

    Output-space direction has length out_features; selected indices are input
    columns. Input-space direction has length in_features; selected indices are
    output rows. Strength0 is exact identity; strength1 removes the direction.
    """
    if weight.ndim != 2 or not weight.is_floating_point() or not torch.isfinite(weight).all():
        raise ValueError("finite floating matrix required")
    if space not in {"output", "input"} or not math.isfinite(strength):
        raise ValueError("explicit space and finite strength required")
    matrix=weight.double() if space == "output" else weight.double().T
    vector=torch.as_tensor(direction, dtype=torch.float64, device=weight.device)
    if vector.ndim != 1 or len(vector) != matrix.shape[0] or not torch.isfinite(vector).all() or vector.norm() == 0:
        raise ValueError("finite nonzero direction with the correct axis length required")
    vector=vector/vector.norm()
    ids=list(range(matrix.shape[1])) if selected is None else list(selected)
    if not ids or len(ids) != len(set(ids)) or any(type(i) is not int or not 0 <= i < matrix.shape[1] for i in ids):
        raise ValueError("unique in-range opposite-axis indices required")
    if strength == 0:
        return weight.clone()
    result=matrix.clone()
    result[:,ids] -= strength*vector[:,None]*(vector @ matrix[:,ids])[None,:]
    result=result if space == "output" else result.T
    result=result.to(weight.dtype)
    if not torch.isfinite(result).all():
        raise ValueError("non-finite directional candidate")
    return result


def random_direction(size, seed):
    generator=torch.Generator().manual_seed(seed)
    vector=torch.randn(size, generator=generator, dtype=torch.float64)
    return vector/vector.norm()


def match_delta_norm(base, candidate, control):
    """Match Frobenius edit magnitude; support/count must also be reported separately."""
    target=(candidate.double()-base.double()).norm()
    delta=control.double()-base.double()
    if target == 0:
        return base.clone()
    if delta.norm() == 0:
        raise ValueError("cannot norm-match a zero control")
    return (base.double()+delta*(target/delta.norm())).to(base.dtype)
