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
