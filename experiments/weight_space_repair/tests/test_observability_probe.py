import numpy as np
from weight_space_repair.observability_probe import fit_predict,metrics,group_weights

def test_train_scaling_no_test_leakage_and_group_weighting():
 x=np.array([[-1.],[-1.],[1.]]);y=[0,0,1];groups=[0,0,1]
 _,a=fit_predict(x,y,groups,[[0.]])
 _,b=fit_predict(x,y,groups,[[100000.]])
 assert a==b and a['train_mean']==[0.]
 np.testing.assert_allclose(group_weights(groups),[.5,.5,1.])

def test_rank_and_threshold_metrics_are_distinct():
 r=metrics([0,0,1,1],[.1,.2,.3,.4],[0,1,2,3])
 assert r['auc']==1 and r['balanced_accuracy']==.5 and r['sensitivity']==0
