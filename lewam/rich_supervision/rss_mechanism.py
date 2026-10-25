"""Partition-safe diagnostics for saved RSS corrective behavior."""
from __future__ import annotations

import numpy as np

from .rss_metrics import case_interval
from .transforms import stable_seed

RUN_ID = "rss-mechanism-20261025-v1"
PROBE_PARTITION_LABEL = "rss-mechanism-probe-partition-v1"
PROBE_PARTITION_SEED = 20261025
PHASES = ("open_raise", "pregrasp", "approach", "secure_lift", "carry", "lower", "release", "retreat")


def episode_partition(episode_ids, *, counts=(65, 14, 14), seed=PROBE_PARTITION_SEED, label=PROBE_PARTITION_LABEL):
    episodes = sorted(set(episode_ids))
    if len(episodes) != len(list(episode_ids)) or len(episodes) != sum(counts):
        raise ValueError("Expected unique episodes matching the declared partition count")
    if any(not str(e).startswith("demo_") for e in episodes):
        raise ValueError("Only original TRAIN demonstration identifiers are allowed")
    if len(counts) != 3 or min(counts) < 1:
        raise ValueError("Fit, development and audit counts must be positive")
    ordered = sorted(episodes, key=lambda e: (stable_seed(seed, e, label), e))
    first, second = counts[0], counts[0] + counts[1]
    result = {"fit": ordered[:first], "development": ordered[first:second], "audit": ordered[second:]}
    flattened = [e for values in result.values() for e in values]
    assert len(flattened) == len(set(flattened)) == len(episodes)
    return result


def assert_train_records(records):
    ids = [r["takeover_id"] for r in records]
    if len(ids) != len(set(ids)):
        raise ValueError("Duplicate corrective case")
    if any(r.get("partition") != "train" or str(r.get("episode_id", "")).startswith(("confirmation", "test")) for r in records):
        raise ValueError("Corrective diagnostics permit original TRAIN records only")


def evenly_spaced_starts(starts, count=12):
    starts = np.asarray(starts, dtype=np.int64)
    if starts.ndim != 1 or not len(starts) or count < 1:
        raise ValueError("Nonempty one-dimensional starts required")
    if len(np.unique(starts)) != len(starts):
        raise ValueError("Duplicate corrective starts")
    starts = np.sort(starts)
    indices = np.unique(np.linspace(0, len(starts) - 1, min(count, len(starts)), dtype=int))
    return starts[indices]


def action_rms_differences(left, right):
    left, right = np.asarray(left, dtype=float), np.asarray(right, dtype=float)
    if left.ndim != 2 or right.ndim != 2 or left.shape[1] != right.shape[1] or left.shape[1] != 7:
        raise ValueError("Expected step-by-seven action arrays")
    steps = min(len(left), len(right))
    if not steps or not np.isfinite(left[:steps]).all() or not np.isfinite(right[:steps]).all():
        raise ValueError("Shared executed actions must be finite")
    return np.sqrt(np.mean((left[:steps] - right[:steps]) ** 2, axis=1))


def first_sustained_divergence(left, right, *, threshold=.10, window=5):
    if not np.isfinite(threshold) or threshold < 0 or window < 1:
        raise ValueError("Invalid divergence threshold or window")
    differences = action_rms_differences(left, right)
    if len(differences) < window:
        return None
    medians = np.asarray([np.median(differences[i:i + window]) for i in range(len(differences) - window + 1)])
    locations = np.flatnonzero(medians >= threshold)
    return int(locations[0]) if len(locations) else None


def outcome_group(frozen_success, candidate_success):
    return {(False, False): "both_fail", (False, True): "candidate_only",
            (True, False): "frozen_only", (True, True): "both_success"}[(bool(frozen_success), bool(candidate_success))]


def masked_action_mse(prediction, target, mask):
    prediction, target = np.asarray(prediction, dtype=float), np.asarray(target, dtype=float)
    mask = np.asarray(mask, dtype=bool)
    if prediction.shape != target.shape or prediction.ndim != 3 or prediction.shape[1:] != (10, 7) or mask.shape != prediction.shape[:2]:
        raise ValueError("Expected actions[N,10,7] and mask[N,10]")
    if not np.isfinite(prediction).all() or not np.isfinite(target[mask]).all() or not mask.any():
        raise ValueError("Finite targets/predictions and valid actions required")
    return float(np.mean((prediction[mask] - target[mask]) ** 2))


def mean_baseline(fit_target, fit_mask, evaluation_target, evaluation_mask):
    fit_target = np.asarray(fit_target, dtype=float)
    fit_mask = np.asarray(fit_mask, dtype=bool)
    if not fit_mask.any():
        raise ValueError("Mean baseline needs fitting actions")
    mean = fit_target[fit_mask].mean(axis=0)
    prediction = np.broadcast_to(mean, np.asarray(evaluation_target).shape)
    return masked_action_mse(prediction, evaluation_target, evaluation_mask)


def persistence_baseline(previous_action, evaluation_target, evaluation_mask):
    previous_action = np.asarray(previous_action, dtype=float)
    evaluation_target = np.asarray(evaluation_target, dtype=float)
    if previous_action.shape != (len(evaluation_target), 7) or not np.isfinite(previous_action).all():
        raise ValueError("One finite previous action per evaluation window required")
    prediction = np.repeat(previous_action[:, None, :], 10, axis=1)
    return masked_action_mse(prediction, evaluation_target, evaluation_mask)


def fit_masked_ridge(features, target, mask, alpha):
    x = np.asarray(features, dtype=np.float64)
    y = np.asarray(target, dtype=np.float64)
    valid = np.asarray(mask, dtype=bool)
    if x.ndim != 2 or y.shape != (len(x), 10, 7) or valid.shape != (len(x), 10) or len(x) < 2:
        raise ValueError("Invalid masked ridge inputs")
    if not np.isfinite(x).all() or not np.isfinite(alpha) or alpha <= 0:
        raise ValueError("Finite features and positive ridge strength required")
    mean, scale = x.mean(0), np.maximum(x.std(0), 1e-8)
    z = (x - mean) / scale
    models = []
    for step in range(10):
        keep = valid[:, step]
        if not keep.any():
            raise ValueError("Each action step needs fitting support")
        zx, ys = z[keep], y[keep, step]
        ym = ys.mean(0)
        gram = zx.T @ zx + alpha * np.eye(z.shape[1])
        coef = np.linalg.solve(gram, zx.T @ (ys - ym))
        models.append((coef, ym))
    return {"feature_mean": mean, "feature_scale": scale, "models": models}


def ridge_predict(model, features):
    x = np.asarray(features, dtype=np.float64)
    z = (x - model["feature_mean"]) / model["feature_scale"]
    return np.stack([z @ coef + mean for coef, mean in model["models"]], axis=1)


def phase_scores(actual, predicted, phases=PHASES):
    actual, predicted = np.asarray(actual), np.asarray(predicted)
    if actual.shape != predicted.shape or actual.ndim != 1:
        raise ValueError("One-dimensional phase labels required")
    scores, support = [], {}
    for phase in phases:
        truth, guess = actual == phase, predicted == phase
        tp = int(np.sum(truth & guess))
        fp = int(np.sum(~truth & guess))
        fn = int(np.sum(truth & ~guess))
        support[phase] = int(truth.sum())
        if support[phase]:
            scores.append(2 * tp / max(1, 2 * tp + fp + fn))
    if not scores:
        raise ValueError("No declared phase support")
    return {"macro_f1": float(np.mean(scores)), "support": support,
            "accuracy": float(np.mean(actual == predicted))}


def gradient_comparison(ordinary, corrective):
    groups = sorted(set(ordinary) & set(corrective))
    if not groups:
        raise ValueError("No shared gradient groups")
    result = {}
    for group in groups:
        left, right = np.asarray(ordinary[group], dtype=float), np.asarray(corrective[group], dtype=float)
        if left.shape != right.shape or not np.isfinite(left).all() or not np.isfinite(right).all():
            raise ValueError("Gradient shape/finite mismatch")
        left_norm, right_norm = float(np.linalg.norm(left)), float(np.linalg.norm(right))
        denominator = left_norm * right_norm
        result[group] = {"ordinary_norm": left_norm, "corrective_norm": right_norm,
            "corrective_ordinary_ratio": right_norm / max(left_norm, 1e-12),
            "cosine": float(np.sum(left * right) / denominator) if denominator else None,
            "opposing": bool(denominator and np.sum(left * right) < 0)}
    return result


def learnability_gate(audit_mse, baseline_mse, *, minimum_reduction=.10):
    values = np.asarray([audit_mse, baseline_mse, minimum_reduction], dtype=float)
    if not np.isfinite(values).all() or audit_mse < 0 or baseline_mse <= 0 or not 0 <= minimum_reduction < 1:
        raise ValueError("Invalid learnability measurements")
    reduction = 1 - audit_mse / baseline_mse
    return {"passed": bool(reduction >= minimum_reduction), "audit_mse": float(audit_mse),
            "baseline_mse": float(baseline_mse), "relative_reduction": float(reduction),
            "minimum_reduction": float(minimum_reduction)}


def episode_interval(values, *, seed=20261025):
    return case_interval(values, seed=seed)
