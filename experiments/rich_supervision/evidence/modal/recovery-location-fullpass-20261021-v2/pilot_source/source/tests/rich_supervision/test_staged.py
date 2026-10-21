import pytest
torch=pytest.importorskip("torch")
from lewam.rich_supervision.staged import add_auxiliary_gradients,set_trainable,trainable_prefixes


def test_cap_preserves_base_and_does_not_shrink_head_gradient():
    x=torch.nn.Parameter(torch.ones(2));y=torch.nn.Parameter(torch.ones(2));head=torch.nn.Parameter(torch.ones(1))
    x.grad=torch.tensor([1.,0.]);y.grad=torch.tensor([1.,0.])
    loss=1000*x.sum()+y.sum()+7*head.sum()
    result=add_auxiliary_gradients(loss,[("projector.weight",x),("trunk.weight",y)],[head],cap=.1)
    assert result["encoder"]["weighted_ratio"]<=.1+1e-7
    assert result["projector"]["weighted_ratio"]==pytest.approx(.1)
    torch.testing.assert_close(x.grad,torch.tensor([1.,0.])+1000*result["weight"])
    torch.testing.assert_close(y.grad,torch.tensor([1.,0.])+result["weight"])
    assert head.grad.item()==7


def test_zero_base_gradient_blocks_auxiliary_encoder_update():
    x=torch.nn.Parameter(torch.ones(2));head=torch.nn.Parameter(torch.ones(1))
    result=add_auxiliary_gradients(x.sum()+head.sum(),[("projector.weight",x)],[head])
    assert result["weight"]==0 and x.grad is None and head.grad.item()==1


def test_read_only_probe_never_changes_existing_body_gradients():
    x=torch.nn.Parameter(torch.ones(2));head=torch.nn.Parameter(torch.ones(1))
    x.grad=torch.tensor([2.,3.])
    add_auxiliary_gradients(x.detach().sum()*head.sum(),[],[head])
    assert torch.equal(x.grad,torch.tensor([2.,3.])) and head.grad.item()==2


def test_schedule_and_frozen_adamw_parameters():
    model=torch.nn.Module();model.encoder=torch.nn.Module();model.encoder.projector=torch.nn.Linear(2,2)
    model.encoder.trunk=torch.nn.Sequential(*[torch.nn.Linear(2,2) for _ in range(8)])
    model.encoder.kp_conv=torch.nn.Linear(2,2);model.policy=torch.nn.Linear(2,2)
    before={n:p.detach().clone() for n,p in model.named_parameters()}
    optimizer=torch.optim.AdamW(model.parameters(),lr=.01,weight_decay=.1)
    assert set_trainable(model,"staged",0)==[]
    assert all(n.startswith("encoder.projector.") for n in set_trainable(model,"staged",1))
    names=set_trainable(model,"staged",4)
    assert any(n.startswith("encoder.trunk.7.") for n in names) and not any(n.startswith("policy.") for n in names)
    sum(p.square().sum() for p in model.parameters() if p.requires_grad).backward();optimizer.step()
    for n,p in model.named_parameters():
        if n not in names:assert torch.equal(p,before[n])
    assert trainable_prefixes("ordinary",0)==("",) and trainable_prefixes("frozen",4)==()
