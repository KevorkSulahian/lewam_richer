"""Development-only incremental action readouts; never score the audit partition."""
import numpy as np
from .research_probes import fit_ridge, fit_mlp, predict, normalization, episode_errors, paired_interval


def evaluate_incremental(features, target, previous, valid, episodes, partitions):
    """Input must already exclude audit rows. All errors use absolute-action fit scale."""
    partitions = np.asarray(partitions)
    if set(partitions) != {'fit','development'}:
        raise ValueError('Only fit/development rows permitted; audit must be excluded upstream')
    fit, dev = partitions == 'fit', partitions == 'development'
    target, previous = np.asarray(target,float), np.asarray(previous,float)
    if target.shape != previous.shape or not np.isfinite(previous).all():
        raise ValueError('Aligned finite previous actions required')
    _, _, _, scale = normalization(previous[fit], target[fit], valid[fit])
    def score(pred):
        errors = episode_errors(pred,target[dev],valid[dev],episodes[dev],scale)
        return dict(mse=float(np.mean(list(errors.values()))),per_episode=errors)
    persistence = score(previous[dev])
    rows = []
    for feature, values in {'previous_only':None, **features}.items():
        x = previous if values is None else np.concatenate([previous,values],axis=1)
        for objective in ('absolute','residual'):
            y = target if objective == 'absolute' else target-previous
            for kind in ('ridge','mlp'):
                candidates = []
                for strength in ((1.,10.,100.) if kind == 'ridge' else (64,)):
                    model = fit_ridge(x[fit],y[fit],valid[fit],strength) if kind == 'ridge' else fit_mlp(x[fit],y[fit],valid[fit])
                    prediction = predict(model,x[dev])
                    if objective == 'residual': prediction += previous[dev]
                    candidates.append(dict(strength=strength,**score(prediction)))
                chosen = min(candidates,key=lambda r:(r['mse'],r['strength']))
                rows.append(dict(feature=feature,objective=objective,kind=kind,**chosen,
                                 candidates=[{k:v for k,v in r.items() if k!='per_episode'} for r in candidates]))
    for row in rows:
        baseline = next(r for r in rows if r['feature']=='previous_only' and r['kind']==row['kind'] and r['objective']==row['objective'])
        delta = [baseline['per_episode'][e]-value for e,value in row['per_episode'].items()]
        row['matched_previous_minus_combined'] = float(np.mean(delta))
        row['descriptive_paired_interval'] = paired_interval(delta)
    return dict(status='complete_development_exploration',persistence=persistence,results=rows,
        rows={k:int(np.sum(partitions==k)) for k in ('fit','development')},
        episodes={k:len(set(episodes[partitions==k])) for k in ('fit','development')},
        audit_rows_scored=0, policy_updates=0, cloud_jobs=0,
        interpretation='Development-selected exploratory scores; intervals are conditional and not selection-adjusted or confirmatory')
