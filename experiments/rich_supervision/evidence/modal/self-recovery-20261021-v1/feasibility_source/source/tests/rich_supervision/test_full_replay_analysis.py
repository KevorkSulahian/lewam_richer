"""Trace interpretation checks independent of simulator/Torch availability."""
import numpy as np
from scripts.rich.analyze_full_replay import compare_replans, first_masked_difference


def test_replan_hashes_align_by_environment_not_batch_row():
    left=[{'step':5,'environments':[0,1],'latent_history_sha256':['a','b'],
        'history_pad_sha256':['p0','p1'],'proposal_sha256':['x','y'],
        'generator_before':'before','generator_after':'after'}]
    right=[{'step':5,'environments':[1,0],'latent_history_sha256':['b','a'],
        'history_pad_sha256':['p1','p0'],'proposal_sha256':['y','x'],
        'generator_before':'changed','generator_after':'after'},
        {'step':10,'environments':[0],'latent_history_sha256':['c'],
        'history_pad_sha256':['p0'],'proposal_sha256':['z'],
        'generator_before':'later','generator_after':'last'}]
    result=compare_replans(left,right)
    assert result['first_global_field_difference']['environments']==5
    assert result['first_global_field_difference']['generator_before']==5
    assert result['steps_present_in_only_one_run']==[10]
    assert all(value is None for values in result['first_difference_by_environment'].values() for value in values)


def test_first_image_hash_mismatch_excludes_inactive_rows_and_keeps_start_id():
    a=np.array([[b'a',b'b'],[b'c',b'd']],dtype='S64');b=a.copy()
    b[0,0]=b'unused';b[1,1]=b'different'
    mask=np.array([[False,True],[True,True]])
    result=first_masked_difference(a,b,mask)
    assert result['first_step_env']==[1,1]
    assert result['first_step_by_environment']==[None,1]
    assert result['unequal_step_environment_rows']==1
