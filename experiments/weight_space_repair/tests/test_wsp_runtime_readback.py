import numpy as np

from weight_space_repair.wsp_runtime_readback import verify_prefix


def test_saved_prefix_checks_state_after_last_action_and_rejects_any_drift(tmp_path):
    source={k:np.arange(10).reshape(5,2) for k in ('actions','states','z','pad','noise','chunk','replan_step')}
    source['rgb']=np.arange(12).reshape(6,2); source['final_state']=np.array([10,11])
    np.savez(tmp_path/'source.npz',**source)
    partial={k:v[:3] for k,v in source.items() if k!='final_state'}
    partial['rgb']=source['rgb'][:4];partial['final_state']=source['states'][3]
    np.savez(tmp_path/'partial.npz',**partial)
    assert verify_prefix(tmp_path/'source.npz',tmp_path/'partial.npz')['all_arrays_exact']
    typed={**partial,'actions':partial['actions'].astype(np.float64)}
    np.savez(tmp_path/'typed.npz',**typed)
    assert not verify_prefix(tmp_path/'source.npz',tmp_path/'typed.npz')['all_arrays_exact']
    partial['actions']=partial['actions'].copy();partial['actions'][2,0]+=1
    np.savez(tmp_path/'changed.npz',**partial)
    result=verify_prefix(tmp_path/'source.npz',tmp_path/'changed.npz')
    assert not result['all_arrays_exact'] and not result['arrays_exact']['actions']
