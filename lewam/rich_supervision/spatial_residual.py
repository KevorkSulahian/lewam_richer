"""Zero-initialized spatial-token readout around an immutable native encoder.

The pooled control repeats the average of the same four cells. Both modes use
identical module shapes, initialization and downstream token layout. This tests
access to spatial variation through a residual readout, not a new backbone.
"""
import torch
from torch import nn
from torch.nn import functional as F
from .research_models import ResearchLeWAM
from .research_program import resolve_config


class SpatialResidualEncoder(nn.Module):
    def __init__(self, source, z_dim, mode, *, channels=512, hidden=64):
        super().__init__()
        if mode not in ('pooled','spatial'):raise ValueError('Unknown spatial control')
        self.source=source.requires_grad_(False).eval();self.mode=mode
        self.query=nn.Linear(z_dim,hidden)
        self.key=nn.Linear(channels,hidden)
        self.value=nn.Linear(channels,hidden)
        self.position=nn.Linear(2,hidden,bias=False)
        self.output=nn.Linear(hidden,z_dim)
        nn.init.zeros_(self.output.weight);nn.init.zeros_(self.output.bias)
        self.register_buffer('coordinates',torch.tensor([[-1.,-1.],[1.,-1.],[-1.,1.],[1.,1.]]))

    def train(self, mode=True):
        super().train(mode);self.source.eval();return self

    def cell_tokens(self, maps):
        cells=F.adaptive_avg_pool2d(maps,(2,2)).flatten(2).transpose(1,2)
        return cells if self.mode=='spatial' else cells.mean(1,keepdim=True).expand(-1,4,-1)

    def forward(self, pixels):
        capture={}
        handle=self.source.trunk.register_forward_hook(lambda module,args,result:capture.update(maps=result))
        try:
            with torch.no_grad():base=self.source(pixels)
        finally:handle.remove()
        cells=self.cell_tokens(capture['maps'].detach())
        keys=self.key(cells)+self.position(self.coordinates)[None]
        scores=(keys*self.query(base)[:,None]).sum(-1)/(keys.shape[-1]**.5)
        summary=(scores.softmax(1)[...,None]*self.value(cells)).sum(1)
        return base+self.output(summary)


def build_arm(cfg, source_state, *, mode, device='cuda'):
    model=ResearchLeWAM(resolve_config(cfg,{'id':'spatial_residual_v1'}))
    model.native.load_state_dict(source_state,strict=True)
    model.native.encoder.crop_size=None
    model.native.encoder=SpatialResidualEncoder(model.native.encoder,cfg['z_dim'],mode)
    model.to(device)
    optimizer=torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],lr=1e-5,weight_decay=1e-4)
    return model,optimizer
