"""Fixed, physical-start-separated ridge probe; diagnostic, not causal evidence."""
import numpy as np


def group_weights(groups):
 groups=np.asarray(groups);ids,counts=np.unique(groups,return_counts=True)
 return np.array([1./counts[np.where(ids==g)[0][0]] for g in groups])


def fit_predict(x,y,groups,test,*,ridge=1.):
 x,y,test=[np.asarray(a,dtype=np.float64) for a in [x,y,test]]
 if (x.ndim!=2 or test.ndim!=2 or test.shape[1]!=x.shape[1] or y.shape!=(len(x),)
     or len(groups)!=len(x) or not all(np.isfinite(a).all() for a in [x,y,test])
     or set(np.unique(y))!={0.,1.} or ridge<=0):raise ValueError('invalid binary probe data')
 w=group_weights(groups);w/=w.sum();mean=w@x;scale=np.sqrt(w@((x-mean)**2));scale=np.maximum(scale,1e-6)
 a=np.column_stack(((x-mean)/scale,np.ones(len(x))));b=np.column_stack(((test-mean)/scale,np.ones(len(test))))
 penalty=np.eye(a.shape[1])*ridge;penalty[-1,-1]=0.
 coefficient=np.linalg.solve(a.T@(w[:,None]*a)+penalty,a.T@(w*y))
 return b@coefficient,dict(train_mean=mean.tolist(),train_scale=scale.tolist(),ridge=ridge)


def metrics(y,score,groups):
 y=np.asarray(y,dtype=bool);s=np.asarray(score);w=group_weights(groups);pred=s>=.5
 if not y.any() or y.all():raise ValueError('both classes required')
 pos=w[y];neg=w[~y];pair=pos[:,None]*neg[None,:]
 differences=s[y,None]-s[~y][None,:]
 auc=float((pair*((differences>0)+.5*(differences==0))).sum()/pair.sum())
 recall=float(w[y&(pred==y)].sum()/w[y].sum());specificity=float(w[~y&(pred==y)].sum()/w[~y].sum())
 return dict(physical_starts=len(set(groups)),samples=len(y),auc=auc,balanced_accuracy=(recall+specificity)/2,
             sensitivity=recall,specificity=specificity,threshold=.5,weighting='equal total weight per physical start')
