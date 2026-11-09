import json
import numpy as np
import pytest

from weight_space_repair.wsp_qualification import compare_prefix,run


def test_prefix_checks_exact_boundary_and_noise(tmp_path):
    reference=dict(actions=np.zeros((5,7)),states=np.arange(18).reshape(6,3),
        rgb=np.zeros((6,2,2,3),dtype=np.uint8),z=np.zeros((3,2,4)),pad=np.zeros((3,2),bool),
        noise=np.zeros((3,10,7)),chunk=np.zeros((3,10,7)),replan_step=np.array([0,2,4]))
    np.savez(tmp_path/'reference.npz',**reference)
    prefix={k:v[:2] for k,v in reference.items()}
    prefix.update(rgb=reference['rgb'][:3],z=reference['z'][:1],pad=reference['pad'][:1],
        noise=reference['noise'][:1],chunk=reference['chunk'][:1],replan_step=np.array([0]),
        final_state=reference['states'][2])
    np.savez(tmp_path/'prefix.npz',**prefix)
    compare_prefix(tmp_path/'prefix.npz',tmp_path/'reference.npz',2)
    prefix['noise'][0,0,0]=1
    np.savez(tmp_path/'bad.npz',**prefix)
    with pytest.raises(ValueError,match='noise'):
        compare_prefix(tmp_path/'bad.npz',tmp_path/'reference.npz',2)


def test_qualification_refuses_paid_or_llm_scope_before_assets(tmp_path):
    contract=tmp_path/'contract.json'
    contract.write_text(json.dumps(dict(status='authorized_frozen',paid_cap_usd=0,llm_call_cap=1)))
    with pytest.raises(ValueError,match='no paid or LLM'):
        run(contract,tmp_path/'forbidden')
    assert not (tmp_path/'forbidden').exists()
