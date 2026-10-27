"""Population and feature-identity checks for the label-only correction."""
from __future__ import annotations

import numpy as np


def fit_development_rows(episodes, split):
    episodes = np.asarray(episodes)
    fit = np.isin(episodes, split['partitions']['fit'])
    development = np.isin(episodes, split['partitions']['development'])
    if np.isin(episodes, split['partitions']['audit']).any():
        raise ValueError('Audit rows are excluded before label reconstruction')
    if not fit.any() or not development.any() or (fit & development).any():
        raise ValueError('Distinct nonempty fit/development partitions required')
    return fit | development


def population_masks(sources, cases, steps, corrections):
    sources, cases, steps = np.asarray(sources), np.asarray(cases), np.asarray(steps)
    if sources.shape != cases.shape or steps.shape != cases.shape:
        raise ValueError('Aligned source identities required')
    corrective = sources == 'corrective'
    if not set(sources) <= {'ordinary', 'corrective'}:
        raise ValueError('Unknown source population')
    takeover = np.asarray([corrections[case]['takeover_step'] if case in corrections else -1 for case in cases])
    prefix = corrective & (steps < takeover)
    post = corrective & (steps >= takeover)
    if (prefix & post).any() or not np.array_equal(prefix | post, corrective):
        raise ValueError('Corrective rows must be exclusively prefix or post-takeover')
    return {'ordinary': ~corrective, 'corrective_prefix': prefix, 'post_takeover': post,
            'pooled': np.ones(len(cases), dtype=bool)}


def require_identical_features(first, second, names):
    for name in names:
        first_array, second_array = np.asarray(first[name]), np.asarray(second[name])
        if first_array.dtype != second_array.dtype or first_array.shape != second_array.shape or first_array.tobytes() != second_array.tobytes():
            raise ValueError(f'Feature bytes differ across historical caches: {name}')
