"""Prospectively fixed statistics for two policies on matched initializations."""
import math
import numpy as np

def summarize_pairs(frozen, candidate, *, replicates=100000, seed=20261103):
    frozen=np.asarray(frozen,dtype=bool)
    candidate=np.asarray(candidate,dtype=bool)
    if frozen.ndim!=1 or frozen.shape!=candidate.shape or not len(frozen):
        raise ValueError("Require nonempty equally sized paired outcome vectors")
    delta=candidate.astype(float)-frozen.astype(float)
    gains=int(np.sum(delta==1));losses=int(np.sum(delta==-1));discordant=gains+losses
    p=min(1.,2*sum(math.comb(discordant,k) for k in range(min(gains,losses)+1))/2**discordant) if discordant else 1.
    rng=np.random.default_rng(seed)
    draws=[]
    for start in range(0,replicates,1000):
        indices=rng.integers(0,len(delta),size=(min(1000,replicates-start),len(delta)))
        draws.extend(delta[indices].mean(axis=1))
    lo,hi=np.quantile(draws,[.025,.975])
    difference=float(delta.mean())
    return dict(initializations=len(delta),frozen_successes=int(frozen.sum()),
        candidate_successes=int(candidate.sum()),frozen_rate=float(frozen.mean()),
        candidate_rate=float(candidate.mean()),gains=gains,losses=losses,
        difference=difference,paired_interval95=[float(lo),float(hi)],
        exact_mcnemar_p=p,improvement_demonstrated=bool(difference>0 and lo>0 and p<.05),
        bootstrap_replicates=replicates,bootstrap_seed=seed)
