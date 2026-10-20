import pytest
torch=pytest.importorskip('torch')
from lewam.rich_supervision.improvements import blend_state


def test_blends_preserve_buffers_and_refuse_incompatible_sources():
    a={'weight':torch.tensor([0.,4.]),'buffer':torch.tensor([1.]),'count':torch.tensor(7)}
    b={'weight':torch.tensor([4.,0.]),'buffer':torch.tensor([1.]),'count':torch.tensor(7)}
    result=blend_state(a,b,{'weight'},.25)
    assert torch.equal(result['weight'],torch.tensor([1.,3.]))
    assert torch.equal(result['buffer'],a['buffer']) and torch.equal(a['weight'],torch.tensor([0.,4.]))
    b['buffer']=torch.tensor([2.])
    with pytest.raises(ValueError,match='Noninterpolated'):blend_state(a,b,{'weight'},.25)
    with pytest.raises(ValueError):blend_state(a,a,{'weight'},.3)


def test_anchor_is_zero_for_identical_policies_and_only_student_gets_gradients():
    from lewam.rich_supervision.anchoring import action_anchor
    class Policy(torch.nn.Module):
        goal_cond=False;num_views=1;num_actions_pred=2;action_raw_dim=1;n_clean_actions=1;n_state_tokens=1;z_dim=3
        def __init__(self):
            super().__init__();self.encoder=torch.nn.Sequential(torch.nn.Flatten(),torch.nn.Linear(3*4*4,3))
        def encode(self,x):return self.encoder(x)
        def forward_mot(self,z,pad,clean,noisy,state,tau,one):
            value=z[:,-1,:1,None].transpose(1,2).expand(-1,2,-1)
            return value+noisy,None
        def _masked_mse(self,a,b,mask):return (a-b).square()[mask].mean()
    a=Policy();b=Policy();b.load_state_dict(a.state_dict());b.requires_grad_(False)
    batch=(torch.zeros(3,2,3,4,4,dtype=torch.uint8),torch.zeros(3,2,dtype=torch.bool),torch.zeros(3,2,1),torch.ones(3,2,dtype=torch.bool))
    state=torch.get_rng_state().clone();assert float(action_anchor(a,b,batch,99,'cpu'))==0
    assert torch.equal(state,torch.get_rng_state())
    with torch.no_grad():a.encoder[1].bias.add_(.1)
    loss=action_anchor(a,b,batch,99,'cpu');loss.backward()
    assert loss>0 and a.encoder[1].bias.grad.abs().sum()>0
    assert all(p.grad is None for p in b.parameters())
