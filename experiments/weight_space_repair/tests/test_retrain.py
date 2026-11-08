import copy

import torch

from weight_space_repair.retrain import preservation
from lewam.rich_supervision.history_pilot import epoch_schedule


class Native(torch.nn.Module):
    def __init__(self):
        super().__init__();self.encoder=torch.nn.Linear(3,2);self.action=torch.nn.Linear(2,7)
        self.flow_alpha_act=1.;self.n_clean_actions=0;self.n_state_tokens=1;self.z_dim=2
    def encode(self,x):return self.encoder(x.mean((-1,-2)))
    def _sample_flow_time(self,n,alpha,device):return torch.rand(n,device=device)
    def forward_mot(self,z,*args):
        return self.action(z.mean(1))[:,None].expand(-1,10,-1),None
    def _masked_mse(self,pred,reference,valid):return ((pred-reference)**2).mean()


class Current(torch.nn.Module):
    def __init__(self):super().__init__();self.native=Native()
    def encode_history(self,x,pad):return self.native.encode(x.flatten(0,2)).reshape(len(x),2,2)


def test_preservation_zero_at_source_has_no_teacher_grad_and_detects_edit():
    torch.manual_seed(7)
    model=Current();teacher=copy.deepcopy(model.native).eval().requires_grad_(False)
    batch=dict(images=torch.rand(3,1,2,3,4,4),history_pad=torch.zeros(3,2,dtype=torch.bool),
        actions=torch.rand(3,10,7),action_valid=torch.ones(3,10,dtype=torch.bool))
    value=preservation(model,teacher,batch)
    assert value.item()==0 and model.training
    value.backward();assert all(p.grad is None for p in teacher.parameters())
    with torch.no_grad():model.native.action.bias.add_(.1)
    changed=preservation(model,teacher,batch)
    assert changed.item()>0


def test_retraining_schedule_covers_both_fit_populations_once_each_pass():
    for epoch in range(5):
        schedule=epoch_schedule(10640,7791,32,7,epoch)
        ordinary=[i for a,b in schedule for i in a];corrective=[i for a,b in schedule for i in b]
        assert sorted(ordinary)==list(range(10640))
        assert sorted(corrective)==list(range(7791))
        assert len(schedule)==333
