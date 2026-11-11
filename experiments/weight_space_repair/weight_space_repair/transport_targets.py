"""Algebra for a preclip command teacher at a fixed final Euler input.

Not a learned policy or causal qualification. Earlier flow steps and hidden
features can change after weight compilation; full native replay remains needed.
"""
import numpy as np


def last_euler_target(q_before, velocity, mean, std, *, steps, coordinates, multiplier, active_mask=None):
    q, v, m, s = [np.asarray(a, dtype=np.float64) for a in (q_before,velocity,mean,std)]
    if (type(steps) is not int or steps < 1 or q.shape != v.shape or q.ndim < 1
            or q.shape[-1] != 7 or m.shape != (7,) or s.shape != (7,)
            or not all(np.isfinite(a).all() for a in (q,v,m,s)) or np.any(s<=0)
            or not np.isfinite(multiplier) or multiplier<=0
            or not coordinates or len(set(coordinates))!=len(coordinates)
            or any(type(i) is not int or i not in range(7) for i in coordinates)):
        raise ValueError('invalid fixed-input Euler target')
    # Match policy's normalization floor.
    s=np.maximum(s,1e-6)
    final=q+v/steps; raw=final*s+m
    mask=np.ones(q.shape[:-1],dtype=bool) if active_mask is None else np.asarray(active_mask)
    if mask.shape!=q.shape[:-1] or mask.dtype!=bool:
        raise ValueError('boolean per-action mask required')
    desired=raw.copy()
    desired[...,list(coordinates)] *= np.where(mask,multiplier,1.)[...,None]
    delta=np.zeros_like(v)
    delta[...,list(coordinates)]=steps*((desired-raw)/s)[...,list(coordinates)]
    return v+delta, dict(raw=raw,desired_preclip=desired,desired_executed=np.clip(desired,-1,1))
