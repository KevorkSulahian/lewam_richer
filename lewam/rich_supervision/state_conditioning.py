"""Optional history-latent adapter; immutable native LeWAM files are not edited."""
import torch
from torch import nn
from .state_information import FEATURE_DIM


class StateConditioner(nn.Module):
    def __init__(self,z_dim,hidden=64):
        super().__init__();self.z_dim=z_dim
        self.adapter=nn.Sequential(nn.Linear(FEATURE_DIM,hidden),nn.SiLU(),nn.Linear(hidden,z_dim))
        nn.init.zeros_(self.adapter[-1].weight);nn.init.zeros_(self.adapter[-1].bias)
    def forward(self,visual_history,state_history,history_pad):
        if visual_history.ndim!=3 or state_history.shape!=(*visual_history.shape[:2],FEATURE_DIM) or visual_history.shape[-1]!=self.z_dim or history_pad.shape!=visual_history.shape[:2]:raise ValueError('Align state features with the actual native image-history rows')
        if history_pad.dtype!=torch.bool or visual_history.device!=state_history.device or history_pad.device!=state_history.device:raise ValueError('Mask/device mismatch')
        if visual_history.dtype!=state_history.dtype or not torch.isfinite(state_history).all():raise ValueError('State dtype/finiteness mismatch')
        residual=self.adapter(state_history).masked_fill(history_pad[...,None],0)
        return visual_history+residual
