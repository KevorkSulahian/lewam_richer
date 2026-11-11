"""FIT-only sparse affine-row target fitting with explicit preservation slack.

Inspired by nathanrs/weight-space-lp; independently implemented using scipy HiGHS.
Unlike its one-sided directional suppression, this variant fits two-sided target
bands. It cannot infer a causal target or guarantee closed-loop preservation.
"""
import numpy as np
from scipy.optimize import linprog
from scipy import sparse


def compile_lp_row(features,target_delta,preservation,*,manifest,target_band=0.,preservation_band=0.,slack_cost=100.,maximum_delta=10.):
    if (manifest.get('partition')!='FIT' or manifest.get('causal_status')!='qualified'
            or not manifest.get('target_provenance_sha256')):
        raise ValueError('requires FIT-only causally qualified target provenance')
    x,y,p=[np.asarray(v,dtype=np.float64) for v in (features,target_delta,preservation)]
    if (x.ndim!=2 or not len(x) or y.shape!=(len(x),) or p.ndim!=2 or not len(p)
            or p.shape[1]!=x.shape[1] or not all(np.isfinite(v).all() for v in (x,y,p))):
        raise ValueError('invalid target/preservation bank')
    if (not all(np.isfinite(v) for v in [target_band,preservation_band,slack_cost,maximum_delta])
            or min(target_band,preservation_band)<0 or min(slack_cost,maximum_delta)<=0):
        raise ValueError('invalid solver bounds')
    xa=np.column_stack((x,np.ones(len(x))));pa=np.column_stack((p,np.ones(len(p))))
    h=np.concatenate((xa,pa)); targets=np.r_[y,np.zeros(len(p))]
    bands=np.r_[np.full(len(x),target_band),np.full(len(p),preservation_band)]
    n,d=h.shape
    # Variables signed update v, |v| epigraph a, per-example slack s.
    I=sparse.eye(d,format='csr');Z=sparse.csr_matrix((d,n))
    H=sparse.csr_matrix(h);O=sparse.csr_matrix((n,d));S=sparse.eye(n,format='csr')
    A=sparse.vstack([sparse.hstack([I,-I,Z]),sparse.hstack([-I,-I,Z]),
                     sparse.hstack([H,O,-S]),sparse.hstack([-H,O,-S])],format='csr')
    b=np.r_[np.zeros(2*d),targets+bands,-targets+bands]
    costs=np.r_[np.zeros(d),np.ones(d),np.full(len(x),slack_cost/len(x)),np.full(len(p),slack_cost/len(p))]
    result=linprog(costs,A_ub=A,b_ub=b,bounds=[(-maximum_delta,maximum_delta)]*d+[(0,None)]*(d+n),method='highs',options={'time_limit':60.})
    if not result.success: raise RuntimeError(f'LP did not reach optimum: {result.message}')
    u=result.x[:d];slack=result.x[2*d:]
    violation=np.maximum(np.abs(h@u-targets)-bands,0.)
    if np.max(violation-slack)>1e-6:raise ValueError('solver constraint verification failed')
    return u,dict(solver='scipy_highs',status='optimal',fitting=True,
        target_rmse=float(np.sqrt(np.mean((xa@u-y)**2))),preservation_rms=float(np.sqrt(np.mean((pa@u)**2))),
        target_max_violation=float(violation[:len(x)].max()),preservation_max_violation=float(violation[len(x):].max()),
        slack_sum=float(slack.sum()),l1=float(np.abs(u).sum()),changed_entries=int(np.count_nonzero(u)),
        limitation='Constraints with slack at cached features; not native task success or a causal certificate')
