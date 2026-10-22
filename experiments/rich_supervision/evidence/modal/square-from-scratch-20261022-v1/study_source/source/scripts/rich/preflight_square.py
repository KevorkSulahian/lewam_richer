"""Discarded real-data native-gradient, exposure and full-run timing gates."""
from pathlib import Path
import argparse
import copy
import json
import math
import os
import sys
import time
os.environ['CUBLAS_WORKSPACE_CONFIG']=':4096:8'
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
import numpy as np
from lewam.rich_supervision.square import *
from lewam.rich_supervision.provenance import atomic_json,file_sha256


def main():
    import torch
    from lewam.rich_supervision.square_training import Experiment
    from lewam.rich_supervision.reproducibility import rng_scope,state_hash
    from lewam.rich_supervision.transforms import stable_seed
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--storage',type=Path,required=True);args=p.parse_args()
    out=output_root(args.storage)/'preflight';out.mkdir(parents=True,exist_ok=False);tick=time.monotonic()
    e=Experiment(args.storage);loader,_=e.loader('train',0);batch,meta=next(iter(loader))
    initial=copy.deepcopy(e.model.state_dict());head=copy.deepcopy(e.head.state_dict())
    # Independent direct-native reference versus the sidecar's disabled-auxiliary path.
    e.model.train();e.optimizer.zero_grad(set_to_none=True)
    with rng_scope(stable_seed(FIT_SEED,0,0,'square-native'),'cuda'):
        native_loss,_,_=e.native.run_batch(batch,e.model,None,e.sigreg,e.cfg,'cuda',True)
    native_loss.backward();reference={n:p.grad.detach().clone() if p.grad is not None else None for n,p in e.model.named_parameters()}
    native_buffers={n:p.detach().clone() for n,p in e.model.named_buffers()}
    native_optimizer=torch.optim.AdamW(e.model.parameters(),lr=1e-4,weight_decay=1e-4)
    torch.nn.utils.clip_grad_norm_(e.model.parameters(),1.,error_if_nonfinite=True);native_optimizer.step()
    native_updated_hash=state_hash(e.model.state_dict());del native_optimizer
    e.model.load_state_dict(initial)
    e.optimizer.zero_grad(set_to_none=True);base,aux,_,_=e.forward(batch,meta,0,0,True);base.backward(retain_graph=True)
    auxiliary=torch.autograd.grad(aux,[p for _,p in e.encoder]+list(e.head.parameters()),allow_unused=True)
    differences=[]
    for name,parameter in e.model.named_parameters():
        other=reference[name]
        assert (other is None)==(parameter.grad is None)
        if other is not None:differences.append(float((parameter.grad-other).abs().max()))
    assert max(differences)==0. and float(base.detach())==float(native_loss.detach())
    assert all(torch.equal(value,native_buffers[name]) for name,value in e.model.named_buffers())
    # Inspect actual sampler targets/crops and episode boundaries, not a second synthetic implementation.
    ds=e.datasets['train'];firsts=set(ds.ep_starts[ds.possible_starts].tolist());inventory={r['episode_id']:r for r in e.split['episodes']}
    assert firsts=={inventory[key]['offset'] for key in e.split['partitions']['train']}
    for i,row in enumerate(meta['row'].tolist()):
        assert torch.equal(batch[2][i],e.actions[row:row+10].float()) if bool(batch[3][i].all()) else True
        for slot,(frame_row,offset) in enumerate(zip(meta['frame_rows'][i].tolist(),meta['crop_offsets'][i].tolist())):
            image=batch[0][i,slot] if slot<2 else batch[4][i,slot-2]
            top,left=offset;assert torch.equal(image,e.frames[frame_row,:,top:top+202,left:left+202])
    assert sum(g is not None and bool(g.abs().sum()>0) for g in auxiliary[:len(e.encoder)])>0
    e.model.load_state_dict(initial);e.head.load_state_dict(head)
    e.update(batch,meta,0,0,'vanilla')
    assert state_hash(e.model.state_dict())==native_updated_hash,'Disabled geometry must preserve the actual native optimizer update'
    del reference,native_buffers,initial,head,native_loss,base,aux,auxiliary
    timings=[];norms=[];torch.cuda.reset_peak_memory_stats()
    for step,(batch,meta) in enumerate(loader):
        if step==64:break
        torch.cuda.synchronize();started=time.monotonic()
        _,_,receipt=e.update(batch,meta,0,step,'location' if step%2 else 'vanilla')
        torch.cuda.synchronize();elapsed=time.monotonic()-started
        if step>=8:timings.append(elapsed)
        norms.append(receipt)
    assert len(timings)>=40
    e.model.eval();e.head.eval();val,_=e.loader('validation',0);val_times=[]
    with torch.no_grad():
        for step,(batch,meta) in enumerate(val):
            if step==8:break
            torch.cuda.synchronize();started=time.monotonic();e.forward(batch,meta,0,step,False);torch.cuda.synchronize()
            if step:val_times.append(time.monotonic()-started)
    train_steps=math.ceil(len(ds)/64);val_steps=math.ceil(len(e.datasets['validation'])/64)
    projected=(train_steps*float(np.percentile(timings,90))+val_steps*float(np.percentile(val_times,90)))*120*1.3+600
    bounded_total=(2*projected+5400+900+8*1800)*.00085992+86400*(.0000131+2*.00000222)
    timing_pass=projected<28800 and bounded_total<80
    assert all(row['raw_aux_encoder_norm']>0 and row['raw_aux_projector_norm']>0 for row in norms)
    summary=dict(status='passed' if timing_pass else 'full_schedule_resource_gate_failed',run_id=RUN_ID,discarded_weights=True,
        initial_model_sha256=e.initial_model,initial_head_sha256=e.initial_head,disabled_native_gradient_max_difference=max(differences),
        disabled_native_loss_exact=True,disabled_native_buffers_exact=True,disabled_native_optimizer_update_exact=True,real_sampler_action_crop_checks=True,
        profile_updates=len(norms),mean_update_seconds=float(np.mean(timings)),p90_update_seconds=float(np.percentile(timings,90)),
        projected_full120_pass_seconds_per_fit=projected,projected_pair_total_resource_proxy_usd_not_invoice=bounded_total,
        gpu=torch.cuda.get_device_name(0),peak_cuda_allocated_bytes=torch.cuda.max_memory_allocated(),
        train_rows=len(ds),validation_rows=len(e.datasets['validation']),train_updates_per_fit=train_steps*120,
        split_sha256=e.split['sha256'],preparation_sha256=file_sha256(e.prepared/'manifest.json'),
        actual_gradient_checks=norms,seconds=time.monotonic()-tick,source_sha256=file_sha256(Path(__file__)))
    atomic_json(out/'summary.json',summary);print(json.dumps({k:v for k,v in summary.items() if k!='actual_gradient_checks'}),flush=True)
    if not timing_pass:raise RuntimeError('Full120-pass schedule exceeds resource reservation; no fits launched or shortened')


if __name__=='__main__':main()
