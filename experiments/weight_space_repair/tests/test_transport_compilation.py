import numpy as np
import pytest
from weight_space_repair.transport_targets import last_euler_target
from weight_space_repair.lp_target_compiler import compile_lp_row
M=dict(partition='FIT',causal_status='qualified',target_provenance_sha256='synthetic_not_real')

def test_euler_target_preclip_and_preserved_coordinates():
 q=np.ones((2,7));v=np.full((2,7),.8);mean=np.arange(7)*.01;std=np.full(7,2.)
 new,info=last_euler_target(q,v,mean,std,steps=8,coordinates=[0,1],multiplier=.5)
 executed=np.clip((q+new/8)*std+mean,-1,1)
 np.testing.assert_allclose(executed,info['desired_executed'])
 np.testing.assert_array_equal(new[:,2:],v[:,2:])
 assert info['desired_preclip'][0,0]>1 # scaling is before clipping, not after

def test_lp_separable_and_conflicting_preservation():
 u,r=compile_lp_row([[1.],[2.]],[1.,2.],[[0.]],manifest=M)
 np.testing.assert_allclose(u,[1.,0.],atol=1e-7)
 assert r['target_max_violation']<1e-7 and r['preservation_max_violation']<1e-7
 _,r=compile_lp_row([[1.]],[1.],[[1.]],manifest=M)
 assert r['slack_sum']>=.999 # cannot both change and preserve identical features
 with pytest.raises(ValueError):compile_lp_row([[1.]],[1.],[[0.]],manifest={**M,'partition':'discovery'})

def test_materializer_rejects_exposure_and_preserves_other_rows(tmp_path):
 import json, torch
 from weight_space_repair.transport_materialize import materialize
 from weight_space_repair.checkpoints import sha256_file,load_state_dict
 def save(name,value):
  p=tmp_path/name;p.write_text(json.dumps(value));return str(p)
 cp=tmp_path/'source.pt';torch.save({'action_out.1.weight':torch.zeros(7,1),'action_out.1.bias':torch.zeros(7),'other':torch.tensor([42.])},cp)
 bank=tmp_path/'bank.npz';np.savez(bank,features=np.array([[1.],[2.]]),target_delta=np.array([[1.,-1.],[2.,-2.]]),preservation=np.array([[0.]]))
 split=save('split.json',dict(FIT=['fit1'],exposed=['disc1'],validation=['val1'],TEST=['test1']))
 causal=save('causal.json',dict(status='qualified',source_sha256=sha256_file(cp)))
 provenance=save('provenance.json',dict(status='qualified',partition='FIT',physical_start_ids=['disc1'],bank_sha256=sha256_file(bank),split_lock_sha256=sha256_file(split)))
 m=dict(status='authorized_frozen',partition='FIT',rows=[0,1],method='lp',solver={},max_changed_entries=4,max_abs_delta=2.,max_l2_delta=3.,checkpoint=str(cp),bank=str(bank),split_lock=split,causal_receipt=causal,target_provenance=provenance)
 for k in ['checkpoint','bank','split_lock','causal_receipt','target_provenance']:m[k+'_sha256']=sha256_file(m[k])
 mp=save('manifest.json',m)
 with pytest.raises(ValueError,match='overlap'):materialize(mp,tmp_path/'rejected')
 assert not (tmp_path/'rejected').exists()
 pv=json.loads(open(provenance).read());pv['physical_start_ids']=['fit1'];save('provenance.json',pv)
 m['target_provenance_sha256']=sha256_file(provenance);save('manifest.json',m)
 r=materialize(mp,tmp_path/'candidate');assert r['status']=='compiled_not_evaluated'
 got=load_state_dict(tmp_path/'candidate/candidate.pt')
 assert got['other'].item()==42 and torch.count_nonzero(got['action_out.1.weight'][2:])==0
 assert got['action_out.1.weight'][0,0]==1 and got['action_out.1.weight'][1,0]==-1


def test_teacher_handles_partial_execution_chunk():
 q=np.ones((10,7));v=np.zeros((10,7));mask=np.zeros(10,dtype=bool);mask[1]=True
 new,info=last_euler_target(q,v,np.zeros(7),np.ones(7),steps=8,coordinates=[0,1],multiplier=.5,active_mask=mask)
 np.testing.assert_array_equal(new[~mask],v[~mask])
 np.testing.assert_allclose(new[1,:2],[-4.,-4.])
 with pytest.raises(ValueError,match='mask'):
  last_euler_target(q,v,np.zeros(7),np.ones(7),steps=8,coordinates=[0,1],multiplier=.5,active_mask=[True])
