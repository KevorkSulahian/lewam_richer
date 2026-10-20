"""Numeric trace comparison; independent of Torch and simulator imports."""
from __future__ import annotations
import hashlib
import numpy as np


def array_sha256(value) -> str:
    array = np.ascontiguousarray(value)
    digest = hashlib.sha256(str((array.dtype.str, array.shape)).encode())
    digest.update(array.tobytes())
    return digest.hexdigest()


def compare_numeric(a, b) -> dict:
    a, b = np.asarray(a), np.asarray(b)
    if a.shape != b.shape or a.dtype != b.dtype:
        raise ValueError("Trace shape/dtype mismatch")
    equal = (a == b) | (np.isnan(a) & np.isnan(b))
    locations = np.argwhere(~equal)
    finite = np.isfinite(a) & np.isfinite(b)
    delta = np.abs(a[finite].astype(np.float64) - b[finite].astype(np.float64))
    return {"equal": bool(equal.all()), "unequal_elements": int((~equal).sum()),
            "first_unequal_index": locations[0].tolist() if len(locations) else None,
            "max_absolute_finite_difference": float(delta.max()) if delta.size else None,
            "nonfinite_pattern_equal": bool(np.array_equal(np.isfinite(a), np.isfinite(b)))}


def compare_hash_rows(a, b) -> dict:
    if len(a) != len(b) or any(len(x) != len(y) for x, y in zip(a, b)):
        raise ValueError("Hash trace shape mismatch")
    differences = [[step, env] for step, (left, right) in enumerate(zip(a, b))
                   for env, (x, y) in enumerate(zip(left, right)) if x != y]
    return {"equal": not differences, "unequal_rows": len(differences),
            "first_unequal_step_env": differences[0] if differences else None}


def seeded_base_initializer(original, next_index, seed):
    """Seed the simulator base without passing unsupported task-constructor kwargs."""
    def initialize(self, *args, **kwargs):
        kwargs["seed"] = int(seed) + int(next_index())
        return original(self, *args, **kwargs)
    return initialize


def compare_trajectory(a, b, active_a, active_b) -> dict:
    """Compare variable-length (step, env, feature) traces without hiding stops.

    All emitted values and jointly executed values are separate comparisons.
    Inactive values may legitimately contain NaN or unused policy proposals.
    """
    a, b = np.asarray(a), np.asarray(b)
    active_a, active_b = np.asarray(active_a, bool), np.asarray(active_b, bool)
    if a.ndim != 3 or b.ndim != 3 or a.shape[1:] != b.shape[1:] or a.dtype != b.dtype:
        raise ValueError("Incompatible trajectory arrays")
    if active_a.shape != a.shape[:2] or active_b.shape != b.shape[:2]:
        raise ValueError("Execution-mask shape mismatch")
    steps = min(len(a), len(b))
    left, right = a[:steps], b[:steps]
    same = (left == right) | (np.isnan(left) & np.isnan(right))
    joint = active_a[:steps] & active_b[:steps]
    mismatch = (~same) & joint[..., None]
    locations = np.argwhere(mismatch)
    finite = np.isfinite(left) & np.isfinite(right) & joint[..., None]
    delta = np.abs(left[finite].astype(float) - right[finite].astype(float))
    mask_diff = np.argwhere(active_a[:steps] != active_b[:steps])
    per_step = []
    for i in range(steps):
        valid = finite[i]
        values = np.abs(left[i][valid].astype(float) - right[i][valid].astype(float))
        per_step.append(float(values.max()) if values.size else None)
    return {"left_steps": len(a), "right_steps": len(b), "shared_steps": steps,
        "lengths_equal": len(a) == len(b), "all_emitted": compare_numeric(left, right),
        "executed": {"equal": not len(locations), "first_unequal_step_env_feature": locations[0].tolist() if len(locations) else None,
            "unequal_elements": int(mismatch.sum()), "max_absolute_finite_difference": float(delta.max()) if delta.size else None,
            "per_step_max_absolute_finite_difference": per_step},
        "execution_masks_equal_on_shared_steps": not len(mask_diff),
        "first_execution_mask_difference": mask_diff[0].tolist() if len(mask_diff) else None,
        "left_executed_counts": active_a.sum(axis=0).tolist(), "right_executed_counts": active_b.sum(axis=0).tolist()}


def validate_execution_masks(masks, terminated, truncated, budgets) -> None:
    """Native wait-mode stops persist, even when skipped slots return false flags."""
    masks = np.asarray(masks, bool)
    terminated, truncated = np.asarray(terminated, bool), np.asarray(truncated, bool)
    budgets = np.asarray(budgets)
    if masks.ndim != 2 or not len(masks) or terminated.shape != masks.shape or truncated.shape != masks.shape:
        raise ValueError("Invalid stop/execution trace shapes")
    if not masks[0].all() or not np.array_equal(masks[1:], (masks & ~(terminated | truncated))[:-1]):
        raise ValueError("Execution masks do not preserve wait-mode stops")
    if budgets.shape != masks.shape[1:] or np.any(masks.sum(axis=0) > budgets):
        raise ValueError("Executed steps exceed native per-start budgets")
