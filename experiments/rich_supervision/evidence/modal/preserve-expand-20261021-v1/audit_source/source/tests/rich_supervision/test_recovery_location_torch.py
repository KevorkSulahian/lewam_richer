"""The new teacher-preservation loss must receive original and adapted visual features."""
import pytest
torch=pytest.importorskip('torch')
from lewam.rich_supervision.recovery_location import location_anchor,make_head,trainable


def test_location_anchor_uses_distinct_teacher_history_and_freezes_teacher():
    class Model(torch.nn.Module):
        def __init__(self):
            super().__init__();self.scale=torch.nn.Parameter(torch.tensor(1.));self.encoder=torch.nn.Identity()
            self.n_clean_actions=0;self.action_raw_dim=7;self.n_state_tokens=1;self.z_dim=192
        def forward_mot(self,h,p,c,a,s,t,o):return a*0+h.mean((1,2))[:,None,None]*self.scale,s
        def _masked_mse(self,a,b,v):return ((a-b).square()*v[:,:,None]).mean()
    student=Model();teacher=Model().requires_grad_(False);h=torch.ones(4,2,192,requires_grad=True);th=h.detach()*2
    loss=location_anchor(student,teacher,h,th,torch.zeros(4,2,dtype=torch.bool),torch.zeros(4,10,7),torch.ones(4,10))
    assert float(loss)==1.;loss.backward();assert h.grad is not None and student.scale.grad is not None and teacher.scale.grad is None
    assert student.training and not student.encoder.training


def test_only_native_visual_tail_and_policy_are_trainable():
    assert trainable('encoder.trunk.7.0.conv1.weight') and trainable('encoder.kp_conv.weight') and trainable('encoder.projector.0.weight')
    assert trainable('blocks.0.attn_action.qkv.weight') and not trainable('encoder.trunk.6.0.conv1.weight')
    assert make_head()(torch.zeros(3,192)).shape==(3,15)
