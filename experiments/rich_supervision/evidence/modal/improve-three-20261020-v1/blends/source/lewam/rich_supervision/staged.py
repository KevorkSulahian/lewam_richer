"""Staged trainability and a per-update cap on auxiliary encoder gradients."""
import math

WARM_HEAD_SHA256="9ed23d1dbe4bdf732dcdb029a54ef29f770d564b8c5d5eb6b70f43ef098f26f9"
WARM_RUN="grounding-check-20261020-v1"
ARMS=("frozen","ordinary","staged")


def trainable_prefixes(arm,epoch):
    if arm not in ARMS or not 0<=epoch<5:raise ValueError("Unknown arm or epoch")
    if arm=="ordinary":return ("",)
    if arm=="frozen" or epoch==0:return ()
    if epoch<3:return ("encoder.projector.",)
    return ("encoder.projector.","encoder.kp_conv.","encoder.trunk.7.")


def set_trainable(model,arm,epoch):
    prefixes=trainable_prefixes(arm,epoch);names=[]
    for name,p in model.named_parameters():
        enabled=bool(prefixes) and name.startswith(prefixes)
        p.requires_grad_(enabled)
        if enabled:names.append(name)
    if prefixes and not names:raise ValueError("Unfreezing schedule matched no parameters")
    return names


def add_auxiliary_gradients(auxiliary,named_encoder_parameters,head_parameters,*,cap=.1):
    """Base backward happens first. Cap body contribution; leave head unweighted.

    Both forwards use the same current weights, but independent image batches.
    The bound applies to raw gradients before a shared model-gradient clip,
    not to Adam's preconditioned parameter displacement.
    """
    import torch
    if not 0<cap<=1:raise ValueError("Gradient cap must be in (0,1]")
    named=[(n,p) for n,p in named_encoder_parameters if p.requires_grad]
    heads=list(head_parameters)
    gradients=torch.autograd.grad(auxiliary,[p for _,p in named]+heads,allow_unused=True)
    body=gradients[:len(named)];head_grads=gradients[len(named):]
    statistics={};weight=1. if named else 0.
    for group in ("encoder","projector"):
        aa=auxiliary.detach().new_zeros(());bb=aa.clone();ab=aa.clone()
        for (name,p),extra in zip(named,body):
            if group=="projector" and not name.startswith("projector."):continue
            base=p.grad
            if base is not None:aa+=base.detach().float().square().sum()
            if extra is not None:bb+=extra.detach().float().square().sum()
            if base is not None and extra is not None:ab+=(base.detach().float()*extra.detach().float()).sum()
        aa,bb,ab=float(aa),float(bb),float(ab);a,b=math.sqrt(aa),math.sqrt(bb)
        if not all(math.isfinite(v) for v in (a,b,ab)):raise ValueError("Nonfinite gradient measurement")
        if b:weight=min(weight,cap*a/b)
        statistics[group]={"base_norm":a,"auxiliary_norm":b,"cosine":max(-1.,min(1.,ab/(a*b))) if a and b else None}
    for group,values in statistics.items():
        a,b=values["base_norm"],values["auxiliary_norm"]
        values["weighted_ratio"]=weight*b/a if a else 0.
        if values["weighted_ratio"]>cap+1e-6:raise ValueError("Per-update auxiliary-gradient cap violated")
    for (_,p),extra in zip(named,body):
        if extra is not None and weight:
            if p.grad is None:p.grad=extra.detach().mul(weight)
            else:p.grad.add_(extra.detach(),alpha=weight)
    for p,g in zip(heads,head_grads):p.grad=None if g is None else g.detach()
    return {"weight":weight,"cap":cap,"measurement":"raw_gradients_before_clipping_not_Adam_displacement",**statistics}
