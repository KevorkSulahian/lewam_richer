import pytest
torch=pytest.importorskip('torch')
from torch import nn
from lewam.rich_supervision.spatial_residual import SpatialResidualEncoder


class Source(nn.Module):
    def __init__(self):
        super().__init__();self.trunk=nn.Conv2d(3,4,1);self.norm=nn.BatchNorm1d(4)
    def forward(self,x):return self.norm(self.trunk(x).mean((2,3)))


def test_exact_initial_parity_source_lock_and_readout_learning():
    torch.manual_seed(7);source=Source().eval();m=SpatialResidualEncoder(source,4,'spatial',channels=4,hidden=3)
    x=torch.randn(3,3,4,4);expected=source(x).detach();before={k:v.clone() for k,v in source.state_dict().items()}
    m.train();torch.testing.assert_close(m(x),expected,rtol=0,atol=0)
    opt=torch.optim.AdamW([p for p in m.parameters() if p.requires_grad],lr=.01)
    for _ in range(3):
        opt.zero_grad();m(x).square().mean().backward();opt.step()
    assert not torch.equal(m(x),expected)
    assert not source.training
    assert all(torch.equal(v,before[k]) for k,v in source.state_dict().items())
    assert all(p.grad is None for p in source.parameters())


def test_control_has_same_parameters_but_removes_cell_variation():
    torch.manual_seed(7);a=SpatialResidualEncoder(Source(),4,'spatial',channels=4,hidden=3)
    torch.manual_seed(7);b=SpatialResidualEncoder(Source(),4,'pooled',channels=4,hidden=3)
    assert all(torch.equal(v,b.state_dict()[k]) for k,v in a.state_dict().items())
    maps=torch.arange(16.).reshape(1,1,4,4).expand(1,4,4,4)
    assert not torch.equal(a.cell_tokens(maps)[:,0],a.cell_tokens(maps)[:,1])
    assert torch.equal(b.cell_tokens(maps)[:,0],b.cell_tokens(maps)[:,1])
