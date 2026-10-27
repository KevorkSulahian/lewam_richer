"""Frozen previous-action perturbations for saved corrective readouts."""
from __future__ import annotations

import numpy as np


def delayed_actions(actions, steps, delay):
    actions = np.asarray(actions, float)
    steps = np.asarray(steps)
    if actions.ndim != 2 or steps.ndim != 1 or delay < 1:
        raise ValueError('Full trace actions, sampled causal steps and positive delay required')
    if not np.issubdtype(steps.dtype, np.integer) or (steps < 0).any():
        raise ValueError('Nonnegative integer steps required')
    result = np.zeros((len(steps), actions.shape[1]), dtype=float)
    for i, step in enumerate(steps):
        index = int(step)-delay
        if index >= 0:
            if index >= len(actions):
                raise ValueError('Step exceeds full trace')
            result[i] = actions[index]
    return result


def perturb_actions(actions, scales, seed, multiplier):
    actions = np.asarray(actions, float)
    scales = np.asarray(scales, float)
    if actions.ndim != 2 or scales.shape != (actions.shape[1],) or (scales <= 0).any():
        raise ValueError('Positive per-dimension action scales required')
    rng = np.random.default_rng(seed)
    standard = rng.standard_normal(actions.shape)
    clipped = np.clip(standard, -2, 2)
    noisy = np.clip(actions+multiplier*scales*clipped, -1, 1)
    return noisy, dict(seed=int(seed), noise_clip_rate=float(np.mean(standard != clipped)),
                       action_clip_rate=float(np.mean(noisy != actions+multiplier*scales*clipped)))


def residual_prediction(model, supplied_history, visual=None):
    from .research_probes import predict
    history = np.asarray(supplied_history, float)
    features = history if visual is None else np.concatenate([history, visual], axis=1)
    return predict(model, features)+history


def mean_row_errors(predictions, targets, valid, scale):
    predictions = np.asarray(predictions, float)
    targets = np.asarray(targets, float)
    if predictions.ndim == 2:
        predictions = predictions[None]
    if predictions.shape[1:] != targets.shape:
        raise ValueError('Prediction draws must align with target rows')
    errors = ((predictions-targets[None])/scale)**2
    return np.mean(errors, axis=0)
