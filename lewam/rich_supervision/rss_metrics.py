"""Case-clustered comparisons, conditional on the locked fitted policies."""
import math
import numpy as np


def case_interval(values,*,seed=20261024,draws=10000):
    values=np.asarray(values,dtype=float)
    if values.ndim!=1 or not len(values) or not np.isfinite(values).all():raise ValueError('Finite independent case contrasts required')
    rng=np.random.default_rng(seed);indices=rng.integers(len(values),size=(draws,len(values)))
    means=values[indices].mean(1)
    return [float(v) for v in np.quantile(means,[.025,.975])]


def compare_policies(candidate,frozen):
    candidate=np.asarray(candidate);frozen=np.asarray(frozen)
    if candidate.ndim!=3 or frozen.ndim!=2 or candidate.shape[1:]!=frozen.shape or not all(candidate.shape):
        raise ValueError('Expected candidate[fit,initialization,noise] and frozen[initialization,noise]')
    if not np.isin(candidate,[0,1]).all() or not np.isin(frozen,[0,1]).all():raise ValueError('Binary task outcomes required')
    difference=candidate.astype(float)-frozen[None].astype(float)
    per_case=difference.mean((0,2));per_seed=difference.mean((1,2));interval=case_interval(per_case)
    gains=int((per_case>0).sum());losses=int((per_case<0).sum());changed=gains+losses
    sign_p=min(1.,2*sum(math.comb(changed,k) for k in range(min(gains,losses)+1))/2**changed) if changed else 1.
    return dict(success=float(candidate.mean()),frozen_success=float(frozen.mean()),difference=float(per_case.mean()),
        paired_95percent_case_interval=interval,per_fit_seed_difference=per_seed.tolist(),
        fit_seed_success=candidate.mean((1,2)).tolist(),independent_initializations=candidate.shape[1],
        continuation_fits=candidate.shape[0],noise_repeats=candidate.shape[2],
        case_direction_counts=dict(gained=gains,lost=losses,unchanged=len(per_case)-changed),
        directional_sign_test_p_value=float(sign_p),directional_test_is_not_a_mean_effect_test=True,
        meets_locked_positive_target=bool(per_case.mean()>=.05 and np.all(per_seed>0) and interval[0]>0),
        uncertainty_scope='Case bootstrap preserves all fit/noise outcomes within each initialization; conditional on one source checkpoint and these fitted policies. No pretraining-population confidence claim.')
