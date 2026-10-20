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


def test_decoded_drift_uses_float_valid_mask_and_preserved_action_units():
    from lewam.rich_supervision.anchoring import decoded_action_drift
    class Policy(torch.nn.Module):
        num_actions_pred=2;action_raw_dim=2
        def __init__(self,offset):
            super().__init__();self.encoder=torch.nn.Identity();self.offset=offset
        def encode(self,pixels):return pixels.mean((-1,-2))
        def predict_actions(self,z,pad,action_noise):
            value=action_noise.clone()+self.offset
            value[:,1]=1000*self.offset  # invalid padded actions must not enter RMS
            return value
    student=Policy(.5);teacher=Policy(0.)
    batch=(torch.zeros(2,2,3,4,4,dtype=torch.uint8),torch.zeros(2,2,dtype=torch.bool),
        torch.zeros(2,2,2),torch.tensor([[1.,0.],[1.,0.]]))
    before=torch.get_rng_state().clone()
    result=decoded_action_drift(student,teacher,batch,7,'cpu',[2.,4.])
    assert result['normalized_rms']==pytest.approx(.5)
    assert result['raw_action_rms_per_dimension']==pytest.approx([1.,2.])
    assert result['valid_actions']==2 and torch.equal(before,torch.get_rng_state())


def test_task_control_detaches_encoder_but_keeps_identical_head_learning():
    from lewam.rich_supervision.task_supervision import task_loss
    torch.manual_seed(7)
    features=torch.nn.Parameter(torch.randn(4,3));head=torch.nn.Linear(3,20)
    geometry=torch.zeros(4,15);binary=torch.tensor([[0.,1.,0.,1.,0.]]).expand(4,-1)
    control,_=task_loss(head(features.detach()),geometry,binary,torch.ones(5))
    control.backward();head_gradient=head.weight.grad.clone()
    assert features.grad is None and head_gradient.abs().sum()>0
    head.zero_grad();active,_=task_loss(head(features),geometry,binary,torch.ones(5));active.backward()
    torch.testing.assert_close(head.weight.grad,head_gradient)
    assert features.grad is not None and features.grad.abs().sum()>0


def test_canonical_checkpoint_anchor_and_full_decoder_interfaces():
    import os
    if not os.environ.get('STABLEWM_HOME'):
        pytest.skip('Requires the project Modal checkpoint Volume')
    from lewam.eval.loaders import load_lewam
    from lewam.rich_supervision.finetuning import SOURCE_POLICY
    from lewam.rich_supervision.anchoring import action_anchor,decoded_action_drift
    from lewam.rich_supervision.staged import set_trainable
    student,cfg=load_lewam(SOURCE_POLICY);teacher,_=load_lewam(SOURCE_POLICY)
    device='cuda' if torch.cuda.is_available() else 'cpu'
    student=student.to(device);teacher=teacher.to(device)
    for model in (student,teacher):model.encoder.crop_size=None;model.eval()
    teacher.requires_grad_(False);set_trainable(student,'staged',1)
    batch=(torch.zeros(2,2,3,202,202,dtype=torch.uint8),torch.zeros(2,2,dtype=torch.bool),
        torch.zeros(2,student.num_actions_pred,student.action_raw_dim),torch.ones(2,student.num_actions_pred))
    with torch.no_grad():
        assert float(action_anchor(student,teacher,batch,7,device))==0.
        result=decoded_action_drift(student,teacher,batch,7,device,cfg['action_std'])
        assert result['normalized_rms']==0.
        bias=list(student.encoder.projector.parameters())[-1]
        bias.add_(torch.linspace(-.01,.01,bias.numel(),device=device).reshape_as(bias))
    loss=action_anchor(student,teacher,batch,7,device);loss.backward()
    assert loss>0 and any(p.grad is not None and p.grad.abs().sum()>0 for p in student.encoder.projector.parameters())
    assert all(p.grad is None for p in teacher.parameters())


def test_unsupported_persistence_target_never_contributes_loss_or_gradient():
    from lewam.rich_supervision.task_supervision import task_loss
    prediction=torch.zeros(4,20,requires_grad=True);geometry=torch.zeros(4,15);binary=torch.zeros(4,5)
    mask=[True,True,True,True,False]
    first,metrics=task_loss(prediction,geometry,binary,torch.ones(5),mask)
    changed=binary.clone();changed[:,-1]=1.
    second,_=task_loss(prediction,geometry,changed,torch.ones(5),mask)
    torch.testing.assert_close(first,second);first.backward()
    assert torch.equal(prediction.grad[:,-1],torch.zeros(4))
    assert prediction.grad[:,15:19].abs().sum()>0
    assert metrics['active_binary_targets']==4 and 'persistent_brier' not in metrics
