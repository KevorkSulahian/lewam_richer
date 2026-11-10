"""Restricted closed-form affine-row compiler; fitting, not strict direct WSP.

The caller must provide FIT-only inputs and independently qualified causal target
provenance. No policy is mutated here; deployment and rollout evaluation remain
separate. Preservation rows carry zero delta targets with explicit weight.
"""
import numpy as np


def compile_row(features, target_delta, preservation, *, ridge, preservation_weight,
                manifest):
    if (manifest.get('partition') != 'FIT' or manifest.get('causal_status') != 'qualified'
            or not manifest.get('target_provenance_sha256')):
        raise ValueError('requires FIT-only causally qualified target provenance')
    x, y, p = [np.asarray(v, dtype=np.float64) for v in (features, target_delta, preservation)]
    if x.ndim != 2 or not len(x) or y.shape != (len(x),) or p.ndim != 2 or not len(p) or p.shape[1] != x.shape[1]:
        raise ValueError('unaligned target/preservation bank')
    if not all(np.isfinite(v).all() for v in (x, y, p)):
        raise ValueError('nonfinite bank')
    if not np.isfinite(ridge) or ridge <= 0 or not np.isfinite(preservation_weight) or preservation_weight <= 0:
        raise ValueError('positive finite regularization required')
    xa = np.column_stack((x, np.ones(len(x))))
    pa = np.column_stack((p, np.ones(len(p))))
    # Mean-normalized losses keep dataset sizes from silently changing weights.
    gram = xa.T@xa/len(x) + preservation_weight*(pa.T@pa)/len(p)
    update = np.linalg.solve(gram + ridge*np.eye(xa.shape[1]), xa.T@y/len(x))
    return update, dict(fitting=True, optimizer_updates=0, gradient_evaluations=0,
        target_rmse=float(np.sqrt(np.mean((xa@update-y)**2))),
        preservation_rms=float(np.sqrt(np.mean((pa@update)**2))),
        changed_entries=int(np.count_nonzero(update)), l2=float(np.linalg.norm(update)),
        ridge=ridge, preservation_weight=preservation_weight,
        limitation='Linear-layer fit only; dtype conversion and closed-loop policy behavior unverified')
