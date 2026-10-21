"""Training-only single-role grounding on the policy's final image latent."""
import torch
from torch import nn
import torch.nn.functional as F


class GroundingHead(nn.Module):
    def __init__(self,z_dim=192):
        super().__init__()
        self.network=nn.Sequential(nn.Linear(z_dim,128),nn.SiLU(),nn.Linear(128,5))

    def forward(self,latent):
        raw=self.network(latent)
        center=raw[...,:2].sigmoid();extent=raw[...,2:4].sigmoid()*.5
        boxes=torch.cat([(center-extent).clamp(0,1),(center+extent).clamp(0,1)],-1)
        return boxes,raw[...,4]


def grounding_loss(predicted,logits,target,box_mask,presence_known):
    # A crop hiding an object is unknown, never a fabricated negative.
    zero=predicted.sum()*0
    count=int(box_mask.sum())
    if count:
        p,t=predicted[box_mask],target[box_mask]
        intersection=(torch.minimum(p[:,2:],t[:,2:])-torch.maximum(p[:,:2],t[:,:2])).clamp_min(0).prod(-1)
        area_p=(p[:,2:]-p[:,:2]).clamp_min(0).prod(-1)
        area_t=(t[:,2:]-t[:,:2]).clamp_min(0).prod(-1)
        union=(area_p+area_t-intersection).clamp_min(1e-8)
        enclosing=(torch.maximum(p[:,2:],t[:,2:])-torch.minimum(p[:,:2],t[:,:2])).clamp_min(0).prod(-1).clamp_min(1e-8)
        giou=intersection/union-(enclosing-union)/enclosing
        box=F.smooth_l1_loss(p,t)+(1-giou).mean()
        iou=(intersection/union).mean().detach()
    else:box,iou=zero,zero.detach()
    presence=F.binary_cross_entropy_with_logits(logits[presence_known],torch.ones_like(logits[presence_known])) if presence_known.any() else zero
    return box+.1*presence,{"box":box,"presence":presence,"iou":iou,"valid_boxes":count,
                           "known_presence":int(presence_known.sum())}


def gradient_norm(loss,parameters,*,retain_graph=True):
    gradients=torch.autograd.grad(loss,list(parameters),retain_graph=retain_graph,allow_unused=True)
    return sum((g.detach().float().square().sum() for g in gradients if g is not None),torch.zeros((),device=loss.device)).sqrt()
