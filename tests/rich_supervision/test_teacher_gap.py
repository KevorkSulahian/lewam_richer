import numpy as np
from lewam.rich_supervision.teacher_gap import observable_vectors,memory_vector,fit_ridge,predict,episode_scores

def test_causal_history_no_current_or_future_action():
    f=np.arange(20*2).reshape(20,2);a=np.arange(20*7).reshape(20,7).astype(float)
    s,l=observable_vectors(f,a,5,np.zeros(7),np.ones(7))
    b=a.copy();b[5:]=999
    ss,ll=observable_vectors(f,b,5,np.zeros(7),np.ones(7))
    np.testing.assert_array_equal(s,ss);np.testing.assert_array_equal(l,ll)
    assert l[-8:].sum()==5
    assert s[18:27].sum()==2 and l[18:27].sum()==6

def test_only_pre_action_memory_schema_and_missing_mask():
    a=memory_vector({'phase':'carry','initial_phase':'carry'})
    b=memory_vector({'phase':'carry','initial_phase':'carry','target':np.zeros((4,4)).tolist()})
    assert a.shape==b.shape and not np.array_equal(a,b)
    import pytest
    with pytest.raises(ValueError):memory_vector({'teacher_action':[0]*7})

def test_equal_episode_weighting_and_fit_only_normalizer():
    x=np.array([[0.],[1.],[3.]]);y=2*x;ep=np.array(['a','a','b'])
    model=fit_ridge(x,y,ep,1.)
    assert model['mean'][0]==1.75
    before=model['mean'].copy();predict(model,np.array([[999.]]))
    np.testing.assert_array_equal(before,model['mean'])
    _,score=episode_scores(np.zeros((3,1)),np.array([[1.],[1.],[3.]]),ep)
    assert score==5.
