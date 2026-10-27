"""Episode-grouped cached-feature probes; no simulator or policy execution.

Linear and nonlinear readouts diagnose accessible information. They cannot by
 themselves establish a task-success improvement or prove unlearnability.
"""
from __future__ import annotations

import numpy as np
from .research_program import cache_identity
from .splits import validate_split


def validate_arrays(features, targets, valid):
    x, y, mask = np.asarray(features, float), np.asarray(targets, float), np.asarray(valid)
    if x.ndim != 2 or y.ndim != 2 or len(x) != len(y) or mask.shape != y.shape or mask.dtype != bool:
        raise ValueError('Expected finite features[N,F], targets[N,D], boolean valid[N,D]')
    if not len(x) or not x.shape[1] or not y.shape[1] or not np.isfinite(x).all() or not np.isfinite(y[mask]).all():
        raise ValueError('Empty/nonfinite probe data')
    if not mask.any(axis=1).all() or not mask.any(axis=0).all():
        raise ValueError('Each row and target coordinate needs observed support')
    return x, np.where(mask, y, 0), mask


def representation_summary(features):
    x = np.asarray(features, float)
    if x.ndim != 2 or len(x) < 2 or not np.isfinite(x).all():
        raise ValueError('At least two finite feature rows required')
    centered = x-x.mean(0)
    variance = centered.var(0)
    eigenvalues = np.linalg.svd(centered, compute_uv=False)**2/max(1, len(x)-1)
    mass = eigenvalues.sum()
    p = eigenvalues[eigenvalues > 0]/mass if mass > 0 else np.array([])
    return dict(rows=len(x), dimensions=x.shape[1], mean_variance=float(variance.mean()),
                near_constant_dimensions=int((variance < 1e-12).sum()),
                effective_rank=float(np.exp(-(p*np.log(p)).sum())) if len(p) else 0.,
                participation_rank=float(mass**2/(eigenvalues@eigenvalues)) if mass else 0.,
                interpretation='Descriptive geometry; not semantic quality or task success')


def normalization(x, y, mask):
    xm, xs = x.mean(0), np.maximum(x.std(0), 1e-8)
    ym = np.sum(y*mask, axis=0)/mask.sum(0)
    ys = np.sqrt(np.sum(np.where(mask, (y-ym)**2, 0), axis=0)/mask.sum(0))
    ys = np.where(ys < 1e-8, 1., ys)
    return xm, xs, ym, ys


def fit_ridge(features, targets, valid, alpha):
    x, y, mask = validate_arrays(features, targets, valid)
    if not np.isfinite(alpha) or alpha <= 0:
        raise ValueError('Positive ridge regularization required')
    xm, xs, ym, ys = normalization(x, y, mask)
    z = (x-xm)/xs
    if mask.all():
        a, b = z, (y-ym)/ys
        am, bm = a.mean(0), b.mean(0)
        a, b = a-am, b-bm
        if a.shape[0] < a.shape[1]:
            weights = a.T @ np.linalg.solve(a@a.T+alpha*np.eye(len(a)), b)
        else:
            weights = np.linalg.solve(a.T@a+alpha*np.eye(a.shape[1]), a.T@b)
        bias = bm-am@weights
    else:
        coefs, intercepts = [], []
        for j in range(y.shape[1]):
            keep = mask[:, j]
            a, b = z[keep], (y[keep, j]-ym[j])/ys[j]
            am, bm = a.mean(0), b.mean()
            a, b = a-am, b-bm
            if a.shape[0] < a.shape[1]:
                coef = a.T @ np.linalg.solve(a@a.T+alpha*np.eye(len(a)), b)
            else:
                coef = np.linalg.solve(a.T@a+alpha*np.eye(a.shape[1]), a.T@b)
            coefs.append(coef); intercepts.append(bm-am@coef)
        weights, bias = np.stack(coefs, axis=1), np.asarray(intercepts)
    return dict(kind='ridge', xm=xm, xs=xs, ym=ym, ys=ys, weights=weights, bias=bias)


def fit_mlp(features, targets, valid, *, seed=7, hidden=64, epochs=200, lr=.01):
    """Small fully trained nonlinear probe; full-batch Adam, fixed endpoint."""
    x, y, mask = validate_arrays(features, targets, valid)
    if hidden < 1 or epochs < 1 or not np.isfinite(lr) or lr <= 0:
        raise ValueError('Invalid nonlinear probe schedule')
    xm, xs, ym, ys = normalization(x, y, mask)
    x, y = (x-xm)/xs, (y-ym)/ys
    rng = np.random.default_rng(seed)
    params = [rng.normal(0, 1/np.sqrt(x.shape[1]), (x.shape[1], hidden)), np.zeros(hidden),
              rng.normal(0, 1/np.sqrt(hidden), (hidden, y.shape[1])), np.zeros(y.shape[1])]
    first, second = [np.zeros_like(p) for p in params], [np.zeros_like(p) for p in params]
    for step in range(1, epochs+1):
        h = np.tanh(x@params[0]+params[1]); pred = h@params[2]+params[3]
        grad = 2*np.where(mask, pred-y, 0)/mask.sum()
        dh = (grad@params[2].T)*(1-h*h)
        grads = [x.T@dh, dh.sum(0), h.T@grad, grad.sum(0)]
        for i, g in enumerate(grads):
            first[i] = .9*first[i]+.1*g; second[i] = .999*second[i]+.001*g*g
            params[i] -= lr*(first[i]/(1-.9**step))/(np.sqrt(second[i]/(1-.999**step))+1e-8)
    if not all(np.isfinite(p).all() for p in params):
        raise ValueError('Nonlinear probe diverged')
    return dict(kind='mlp', xm=xm, xs=xs, ym=ym, ys=ys, params=params)


def predict(model, features):
    x = (np.asarray(features, float)-model['xm'])/model['xs']
    if model['kind'] == 'ridge':
        z = x@model['weights']+model['bias']
    else:
        w, b, v, c = model['params']; z = np.tanh(x@w+b)@v+c
    return z*model['ys']+model['ym']


def episode_errors(prediction, target, valid, episodes, scale):
    errors = ((prediction-target)/scale)**2
    return _group_errors(errors, valid, episodes)


def _group_errors(errors, valid, episodes):
    return {str(e): float(errors[episodes == e][valid[episodes == e]].mean())
            for e in sorted(set(episodes.tolist()))}


def paired_interval(values, *, seed=20261027, draws=10000):
    values = np.asarray(values, float)
    if values.ndim != 1 or len(values) < 2 or not np.isfinite(values).all():
        raise ValueError('At least two finite episode contrasts required')
    rng = np.random.default_rng(seed)
    means = values[rng.integers(0, len(values), (draws, len(values)))].mean(1)
    return [float(v) for v in np.quantile(means, [.025, .975])]


def evaluate_features(features, targets, valid, episodes, split, *, previous=None):
    """Select strength on development only; report audit after fixed selection."""
    validate_split(split)
    x, y, mask = validate_arrays(features, targets, valid)
    episodes = np.asarray(episodes)
    if episodes.shape != (len(x),) or set(episodes.tolist()) - set(sum(split['partitions'].values(), [])):
        raise ValueError('Rows outside approved TRAIN adaptation groups')
    groups = {key: np.isin(episodes, ids) for key, ids in split['partitions'].items()}
    if set(groups) != {'fit', 'development', 'audit'}:
        raise ValueError('Three grouped probe partitions required')
    for key, keep in groups.items():
        if len(set(episodes[keep])) < 2 or not mask[keep].any(axis=0).all():
            raise ValueError(f'Insufficient episode/target support in {key}')
    fit, dev, audit = (groups[k] for k in ('fit', 'development', 'audit'))
    _, _, mean, scale = normalization(x[fit], y[fit], mask[fit])
    candidates = [('ridge', a, fit_ridge(x[fit], y[fit], mask[fit], a)) for a in (1., 10., 100.)]
    candidates.append(('mlp', 64, fit_mlp(x[fit], y[fit], mask[fit])))
    reports = {}
    for kind in ('ridge', 'mlp'):
        eligible = [r for r in candidates if r[0] == kind]
        ranked = []
        for _, strength, model in eligible:
            errors = episode_errors(predict(model, x[dev]), y[dev], mask[dev], episodes[dev], scale)
            ranked.append((float(np.mean(list(errors.values()))), strength, model))
        score, strength, model = min(ranked, key=lambda r: (r[0], r[1]))
        prediction = predict(model, x[audit])
        errors = episode_errors(prediction, y[audit], mask[audit], episodes[audit], scale)
        baseline = episode_errors(np.broadcast_to(mean, y[audit].shape), y[audit], mask[audit], episodes[audit], scale)
        delta = [baseline[e]-errors[e] for e in errors]
        reports[kind] = dict(selected_strength=strength, development_episode_mse=score,
            audit_episode_mse=errors, audit_mean=float(np.mean(list(errors.values()))),
            mean_baseline_audit=float(np.mean(list(baseline.values()))),
            paired_mean_baseline_minus_probe_interval=paired_interval(delta),
            per_dimension_raw_rmse=np.sqrt(np.sum(np.where(mask[audit], (prediction-y[audit])**2, 0), axis=0)/mask[audit].sum(0)).tolist())
        if previous is not None:
            previous = np.asarray(previous, float)
            if previous.shape != y.shape or not np.isfinite(previous).all():
                raise ValueError('Persistence baseline must align with every target coordinate')
            p = episode_errors(previous[audit], y[audit], mask[audit], episodes[audit], scale)
            reports[kind]['persistence_baseline_audit'] = float(np.mean(list(p.values())))
    return dict(readouts=reports, geometry_fit=representation_summary(x[fit]),
                target_scaling='fit-only per-coordinate standard deviation',
                uncertainty='episode-clustered, conditional on source features and fitted readouts',
                improved_task_success_established=False, universal_unlearnability_established=False)


def fit_softmax(features, labels, *, hidden=0, weight_decay=1e-3, seed=7, epochs=200, lr=.01):
    x = np.asarray(features, float)
    labels = np.asarray(labels)
    if x.ndim != 2 or not len(x) or not x.shape[1] or not np.isfinite(x).all():
        raise ValueError('Finite feature matrix required')
    if labels.shape != (len(x),) or not np.issubdtype(labels.dtype, np.integer) or labels.min() < 0:
        raise ValueError('Integer class labels required')
    classes = int(labels.max())+1
    if classes < 2 or len(np.unique(labels)) != classes or hidden < 0 or weight_decay <= 0 or epochs < 1 or lr <= 0:
        raise ValueError('Complete class support and positive probe schedule required')
    xm, xs = x.mean(0), np.maximum(x.std(0), 1e-8)
    x = (x-xm)/xs
    target = np.eye(classes)[labels]
    rng = np.random.default_rng(seed)
    if hidden:
        params = [rng.normal(0, 1/np.sqrt(x.shape[1]), (x.shape[1], hidden)), np.zeros(hidden),
                  rng.normal(0, 1/np.sqrt(hidden), (hidden, classes)), np.zeros(classes)]
    else:
        params = [np.zeros((x.shape[1], classes)), np.zeros(classes)]
    first, second = [np.zeros_like(p) for p in params], [np.zeros_like(p) for p in params]
    for step in range(1, epochs+1):
        if hidden:
            h = np.tanh(x@params[0]+params[1])
            logits = h@params[2]+params[3]
        else:
            logits = x@params[0]+params[1]
        logits = logits-logits.max(1, keepdims=True)
        probabilities = np.exp(logits)
        probabilities /= probabilities.sum(1, keepdims=True)
        grad = (probabilities-target)/len(x)
        if hidden:
            dh = (grad@params[2].T)*(1-h*h)
            grads = [x.T@dh+weight_decay*params[0], dh.sum(0), h.T@grad+weight_decay*params[2], grad.sum(0)]
        else:
            grads = [x.T@grad+weight_decay*params[0], grad.sum(0)]
        for i, g in enumerate(grads):
            first[i] = .9*first[i]+.1*g
            second[i] = .999*second[i]+.001*g*g
            params[i] -= lr*(first[i]/(1-.9**step))/(np.sqrt(second[i]/(1-.999**step))+1e-8)
    if not all(np.isfinite(p).all() for p in params):
        raise ValueError('Classification probe diverged')
    return dict(kind='softmax_mlp' if hidden else 'softmax_linear', xm=xm, xs=xs, classes=classes, params=params)


def predict_proba(model, features, temperature=1.):
    if not np.isfinite(temperature) or temperature <= 0:
        raise ValueError('Positive finite temperature required')
    x = (np.asarray(features, float)-model['xm'])/model['xs']
    if model['kind'] == 'softmax_mlp':
        w, b, v, c = model['params']
        logits = np.tanh(x@w+b)@v+c
    else:
        w, b = model['params']
        logits = x@w+b
    logits = (logits-logits.max(1, keepdims=True))/temperature
    probabilities = np.exp(logits)
    return probabilities/probabilities.sum(1, keepdims=True)


def classification_metrics(labels, probabilities):
    labels = np.asarray(labels)
    probabilities = np.asarray(probabilities, float)
    if labels.shape != (len(probabilities),) or probabilities.ndim != 2 or not np.isfinite(probabilities).all():
        raise ValueError('Aligned labels and probabilities required')
    if (probabilities < 0).any() or not np.allclose(probabilities.sum(1), 1):
        raise ValueError('Invalid class probabilities')
    predicted = probabilities.argmax(1)
    scores, support = [], {}
    for label in range(probabilities.shape[1]):
        truth, guess = labels == label, predicted == label
        tp = int(np.sum(truth & guess)); fp = int(np.sum(~truth & guess)); fn = int(np.sum(truth & ~guess))
        support[str(label)] = int(truth.sum())
        if support[str(label)]:
            scores.append(2*tp/max(1, 2*tp+fp+fn))
    onehot = np.eye(probabilities.shape[1])[labels]
    return dict(accuracy=float(np.mean(labels == predicted)), macro_f1=float(np.mean(scores)),
        log_loss=float(-np.log(np.maximum(probabilities[np.arange(len(labels)), labels], 1e-15)).mean()),
        brier=float(np.square(probabilities-onehot).sum(1).mean()), support=support)


def evaluate_classification(features, targets, valid, episodes, split):
    validate_split(split)
    x, y, mask = validate_arrays(features, targets, valid)
    if y.shape[1] != 1 or not mask.all() or not np.equal(y, np.floor(y)).all() or (y < 0).any():
        raise ValueError('Classification cache needs one fully observed integer class per row')
    labels = y[:, 0].astype(np.int64)
    episodes = np.asarray(episodes)
    groups = {key: np.isin(episodes, ids) for key, ids in split['partitions'].items()}
    if set(groups) != {'fit', 'development', 'audit'} or any(len(set(episodes[keep])) < 2 for keep in groups.values()):
        raise ValueError('Three episode-grouped classification partitions required')
    fit, dev, audit = (groups[k] for k in ('fit', 'development', 'audit'))
    classes = int(labels[fit].max())+1
    if len(np.unique(labels[fit])) != classes or (labels >= classes).any():
        raise ValueError('Fit partition must support every declared class')
    reports = {}
    for kind, hidden, strengths in (('linear', 0, (1e-4, 1e-3, 1e-2)), ('mlp', 64, (1e-3,))):
        candidates = []
        for strength in strengths:
            model = fit_softmax(x[fit], labels[fit], hidden=hidden, weight_decay=strength)
            uncalibrated = predict_proba(model, x[dev])
            temperatures = (.5, .75, 1., 1.5, 2., 3., 5.)
            losses = [classification_metrics(labels[dev], predict_proba(model, x[dev], t))['log_loss'] for t in temperatures]
            temperature = temperatures[min(range(len(temperatures)), key=lambda i: (losses[i], temperatures[i]))]
            per_episode = {str(e): classification_metrics(labels[dev][episodes[dev] == e],
                predict_proba(model, x[dev][episodes[dev] == e], temperature))['log_loss'] for e in sorted(set(episodes[dev]))}
            candidates.append((float(np.mean(list(per_episode.values()))), strength, temperature, model))
        score, strength, temperature, model = min(candidates, key=lambda row: (row[0], row[1], row[2]))
        probabilities = predict_proba(model, x[audit], temperature)
        metrics = classification_metrics(labels[audit], probabilities)
        per_episode = {str(e): classification_metrics(labels[audit][episodes[audit] == e],
            probabilities[episodes[audit] == e]) for e in sorted(set(episodes[audit]))}
        prior = np.bincount(labels[fit], minlength=classes)/fit.sum()
        baseline_probabilities = np.broadcast_to(prior, probabilities.shape)
        baseline = classification_metrics(labels[audit], baseline_probabilities)
        baseline_episode = {str(e): classification_metrics(labels[audit][episodes[audit] == e],
            baseline_probabilities[episodes[audit] == e])['log_loss'] for e in per_episode}
        delta = [baseline_episode[e]-per_episode[e]['log_loss'] for e in per_episode]
        reports[kind] = dict(selected_weight_decay=strength, temperature=temperature,
            development_episode_log_loss=score, audit=metrics, audit_per_episode=per_episode,
            fit_prior_baseline_audit=baseline,
            paired_baseline_minus_probe_log_loss_interval=paired_interval(delta))
    return dict(readouts=reports, geometry_fit=representation_summary(x[fit]),
        target_scaling='fit-only feature standardization; development-only temperature calibration',
        uncertainty='episode-clustered, conditional on source features and fitted readouts',
        improved_task_success_established=False, universal_unlearnability_established=False)


def validate_cache(manifest, arrays, split):
    validate_split(split)
    if manifest.get('version') != 'lewam-feature-cache-v2' or manifest.get('evidence_kind') not in {'real', 'synthetic'}:
        raise ValueError('Versioned, explicitly labeled cache required')
    episodes, steps = arrays['episode_ids'], arrays['steps']
    if episodes.ndim != 1 or episodes.dtype.kind not in {'U', 'S'} or steps.shape != episodes.shape or steps.dtype.kind not in {'i', 'u'} or (steps < 0).any():
        raise ValueError('String episode IDs and nonnegative integer causal steps required')
    # Source variant/case is required because a TRAIN episode may have two takeovers.
    cases = arrays['case_ids']
    if cases.shape != episodes.shape or cases.dtype.kind not in {'U', 'S'}:
        raise ValueError('String case IDs required')
    identities = list(zip(episodes.tolist(), cases.tolist(), steps.tolist()))
    if len(identities) != len(set(identities)):
        raise ValueError('Duplicate feature rows')
    if len(arrays['targets']) != len(episodes):
        raise ValueError('Target identities do not align')
    if not manifest.get('features'):
        raise ValueError('No representation stages declared')
    for key, meta in manifest['features'].items():
        if meta['split_sha256'] != split['sha256'] or meta['cache_key'] != cache_identity(meta):
            raise ValueError('Stale feature cache/split identity')
        validate_arrays(arrays[key], arrays['targets'], arrays['valid'])
