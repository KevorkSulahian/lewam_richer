"""Observational Q/K attention reconstruction without changing native SDPA outputs."""
from __future__ import annotations

from contextlib import contextmanager
import math
import torch


def attention_probabilities(qkv, heads, mask):
    batch,tokens,three_dim=qkv.shape
    if three_dim % (3*heads):
        raise ValueError("QKV/head shape mismatch")
    q,k,_=qkv.reshape(batch,tokens,3,heads,three_dim//(3*heads)).permute(2,0,3,1,4)
    scores=(q.float() @ k.float().transpose(-1,-2))/math.sqrt(q.shape[-1])
    if mask is not None:
        if mask.dtype == torch.bool:
            scores=scores.masked_fill(~mask, float("-inf"))
        else:
            scores=scores+mask.float()
    probabilities=torch.nan_to_num(scores.softmax(-1), nan=0.)
    return probabilities


@contextmanager
def capture_attention(model, *, max_calls=32):
    """Capture each block/flow call's native Q,K and effective mask, on CPU.

    Reconstructed probabilities are diagnostics, not the internal values of a
    fused SDPA kernel. Registering hooks never substitutes the attention output.
    Each block contributes one record per flow step; preserve this index.
    """
    if type(max_calls) is not int or max_calls < 1:
        raise ValueError("positive capture limit required")
    records=[]; handles=[]; pending={}; counters={}
    try:
        for index,block in enumerate(model.blocks):
            counters[index]=0
            def before(_module, args, kwargs, *, i=index):
                pending[i]={"mask":args[1] if len(args)>1 else kwargs["mask"]}
            def state(_module, _args, output, *, i=index):
                pending[i]["state"]=output.detach()
            def action(_module, _args, output, *, i=index, heads=block.n_heads):
                if len(records) >= max_calls:
                    raise ValueError("attention capture limit exceeded")
                context=pending[i]
                qkv=torch.cat((context["state"], output.detach()),dim=1)
                probabilities=attention_probabilities(qkv, heads, context["mask"]).cpu()
                records.append(dict(block=i, flow_call=counters[i], probabilities=probabilities,
                    method="reconstructed_from_executed_QK_and_effective_mask"))
                counters[i]+=1
                pending[i]={}
            handles.append(block.register_forward_pre_hook(before, with_kwargs=True))
            handles.append(block.qkv_state.register_forward_hook(state))
            handles.append(block.qkv_action.register_forward_hook(action))
        yield records
    finally:
        for handle in handles:
            handle.remove()


def summarize_attention(records, token_indices):
    """Keep block/flow/head and query/key groups explicit; padding remains masked."""
    def positions(value, length):
        if isinstance(value, slice):
            return list(range(length))[value]
        return torch.as_tensor(value).reshape(-1).tolist()
    summary=[]
    for row in records:
        values=row["probabilities"]
        for query_group,query in token_indices.items():
            qi=positions(query, values.shape[-2])
            if not qi:
                continue
            for key_group,key in token_indices.items():
                ki=positions(key, values.shape[-1])
                if not ki:
                    continue
                mass=values[:,:,qi][:,:,:,ki].sum(-1).mean((0,2))
                for head,value in enumerate(mass):
                    summary.append(dict(block=row["block"], flow_call=row["flow_call"], head=head,
                        query_group=query_group, key_group=key_group, mean_attention_mass=float(value)))
    return summary


@contextmanager
def suppress_action_head(model, block_index, head_index):
    """Zero one action stream head's contribution before the output projection."""
    block=model.blocks[block_index]
    if type(head_index) is not int or not 0 <= head_index < block.n_heads:
        raise ValueError("invalid head")
    width=block.dim//block.n_heads
    def hook(_module, args):
        value=args[0].clone()
        value[...,head_index*width:(head_index+1)*width]=0
        return (value, *args[1:])
    handle=block.out_action.register_forward_pre_hook(hook)
    try:
        yield
    finally:
        handle.remove()
