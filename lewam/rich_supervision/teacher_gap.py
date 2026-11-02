"""Pure offline feature construction and episode-weighted ridge diagnostics."""
import numpy as np
PHASES=('open_raise','pregrasp','approach','secure_lift','carry','lower','release','retreat')
SCALARS=('grasp_streak','index','initial_grasp','missing','open_ticks','pickup_height','retries','ticks','waypoint_ticks')

def memory_vector(memory):
    allowed=set(SCALARS)|{'phase','initial_phase','target','placement_rotation'}
    if set(memory)-allowed:raise ValueError('Unknown memory field')
    out=[]
    for key in ('phase','initial_phase'):
        value=memory.get(key)
        if value is not None and value not in PHASES:raise ValueError('Unknown phase')
        out.extend(float(value==p) for p in PHASES);out.append(float(value is not None))
    for key in SCALARS:
        value=memory.get(key);out.extend([float(value) if value is not None else 0.,float(value is not None)])
    for key,shape in [('target',(4,4)),('placement_rotation',(3,3))]:
        value=memory.get(key)
        if value is None:out.extend([0.]*(np.prod(shape)+1))
        else:
            a=np.asarray(value,dtype=float)
            if a.shape!=shape:raise ValueError('Wrong memory shape')
            out.extend(a.ravel());out.append(1.)
    a=np.asarray(out,float)
    if not np.isfinite(a).all():raise ValueError('Nonfinite memory')
    return a

def observable_vectors(features,actions,step,mean,std):
    # Blocks share slots: oldest ... current9frames, masks9,8past actions,masks8.
    d=features.shape[1];short=np.zeros(9*d+9+8*7+8);long=short.copy()
    for lag in range(9):
        t=step-lag;slot=8-lag
        if t>=0:
            long[slot*d:(slot+1)*d]=features[t];long[9*d+slot]=1
            if lag<2:short[slot*d:(slot+1)*d]=features[t];short[9*d+slot]=1
    for lag in range(1,9):
        t=step-lag;slot=8-lag
        if t>=0:
            long[9*d+9+slot*7:9*d+9+(slot+1)*7]=(actions[t]-mean)/std
            long[-8+slot]=1
    return short,long

def episode_weights(episodes):
    _,inverse,counts=np.unique(episodes,return_inverse=True,return_counts=True)
    return 1./counts[inverse]/len(counts)

def fit_ridge(x,y,episodes,alpha):
    # Weighted mean/variance and ridge objective use equal episode mass.
    w=episode_weights(episodes);mean=w@x
    scale=np.sqrt(w@((x-mean)**2));scale[scale<1e-8]=1
    z=(x-mean)/scale;target=w@y;centered=y-target
    a=z.T@(w[:,None]*z);a.flat[::len(a)+1]+=alpha
    coef=np.linalg.solve(a,z.T@(w[:,None]*centered))
    return dict(mean=mean,scale=scale,target_mean=target,coef=coef)

def predict(model,x):
    return ((x-model['mean'])/model['scale'])@model['coef']+model['target_mean']

def episode_scores(pred,target,episodes):
    errors=(pred-target)**2
    result={str(ep):errors[episodes==ep].mean(axis=0).tolist() for ep in sorted(set(episodes))}
    return result,float(np.mean(list(result.values())))

def comparison(baseline,candidate,episodes,seed=20261102):
    base=np.array([np.mean(baseline[e]) for e in episodes]);new=np.array([np.mean(candidate[e]) for e in episodes])
    delta=base-new;rng=np.random.default_rng(seed)
    samples=delta[rng.integers(0,len(delta),(10000,len(delta)))].mean(1)
    interval=np.quantile(samples,[.025,.975]).tolist()
    reduction=float(delta.mean()/base.mean()) if base.mean()>0 else None
    return dict(absolute_reduction=float(delta.mean()),relative_reduction=reduction,interval=interval,
                screen_passed=bool(reduction is not None and reduction>=.1 and interval[0]>0),episodes=len(episodes))
