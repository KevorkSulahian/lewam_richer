"""Exactly120 full data passes; fixed final endpoints and per-pass continuation state."""
from pathlib import Path
import argparse
import json
import os
import sys
import time
os.environ['CUBLAS_WORKSPACE_CONFIG']=':4096:8'
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
import numpy as np
from lewam.rich_supervision.square import *
from lewam.rich_supervision.provenance import atomic_json,file_sha256,utc_now


def main():
    import torch
    from lewam.rich_supervision.square_training import Experiment
    from lewam.rich_supervision.reproducibility import atomic_torch_save,rng_state,state_hash
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--storage',type=Path,required=True);p.add_argument('--arm',choices=ARMS,required=True);args=p.parse_args()
    root=output_root(args.storage);preflight=json.loads((root/'preflight/summary.json').read_text());assert preflight['status']=='passed'
    out=root/'fits'/args.arm;out.mkdir(parents=True,exist_ok=False)
    checkpoint=args.storage/'checkpoints'/policy_name(args.arm);checkpoint.mkdir(parents=True,exist_ok=False)
    tick=time.monotonic();e=Experiment(args.storage)
    assert e.initial_model==preflight['initial_model_sha256'] and e.initial_head==preflight['initial_head_sha256']
    atomic_json(checkpoint/'lewam_config.json',e.model_cfg)
    count=len(e.datasets['train']);coverage=np.zeros(count,np.uint16);history=[];orders=[];resumes=[];updates=0
    config=dict(protocol=primary_protocol(),arm=args.arm,initial_model_sha256=e.initial_model,initial_head_sha256=e.initial_head,
                split_sha256=e.split['sha256'],preparation_sha256=file_sha256(e.prepared/'manifest.json'),
                source_sha256=file_sha256(Path(__file__)),training_library_sha256=file_sha256(ROOT/'lewam/rich_supervision/square_training.py'),
                trainable_names=[name for name,_ in e.model.named_parameters()],geometry_mean=e.geometry_mean.tolist(),geometry_std=e.geometry_std.tolist(),
                policy=policy_name(args.arm),checkpoint=str(checkpoint),pretrained=False)
    atomic_json(out/'run_config.json',config)
    with (out/'gradients.jsonl').open('w') as stream:
        for epoch in range(PASSES):
            scale=e.native.lr_scale(epoch,10,PASSES)
            for group in e.optimizer.param_groups:group['lr']=(1e-3 if group['name']=='geometry' else 1e-4)*scale
            loader,order=e.loader('train',epoch);sums={};seen=0;visited=[];start_epoch=time.monotonic()
            for step,(batch,meta) in enumerate(loader):
                terms,n,gradient=e.update(batch,meta,epoch,step,args.arm)
                stream.write(json.dumps(gradient,allow_nan=False)+'\n');updates+=1;seen+=n;visited.extend(meta['row'].tolist())
                for key,value in terms.items():sums[key]=sums.get(key,0)+value*n
                if step%100==0:
                    stream.flush();atomic_json(out/'progress.json',dict(pass_number=epoch+1,updates=updates,seen_this_pass=seen,total_rows=count,updated_at=utc_now()))
            assert seen==count and len(set(visited))==count
            expected=e.datasets['train'].frame_starts[e.datasets['train'].possible_starts].numpy()[order]
            assert np.array_equal(visited,expected)
            coverage+=1;assert np.all(coverage==epoch+1);orders.append(array_hash(np.asarray(visited,np.int64)))
            validation,val_count=e.validate()
            history.append(dict(pass_number=epoch+1,updates=updates,training={k:v/seen for k,v in sums.items()},validation=validation,
                                validation_rows=val_count,training_rows=seen,seconds=time.monotonic()-start_epoch,learning_rate=1e-4*scale))
            resume=checkpoint/'square_full.pt'
            atomic_torch_save(dict(model=e.model.state_dict(),head=e.head.state_dict(),optimizer=e.optimizer.state_dict(),
                rng=rng_state(),exposures=coverage,pass_number=epoch+1,updates=updates,history=history,order_hashes=orders,
                initial_model_sha256=e.initial_model,initial_head_sha256=e.initial_head,split_sha256=e.split['sha256']),resume)
            resumes.append(dict(pass_number=epoch+1,sha256=file_sha256(resume),bytes=resume.stat().st_size))
            if epoch+1 in (30,60,90,120):atomic_torch_save(e.model.state_dict(),checkpoint/f'pass_{epoch+1}.pt')
            atomic_json(out/'history.json',history);atomic_json(out/'resume_history.json',resumes)
            atomic_json(out/'progress.json',dict(completed_passes=epoch+1,updates=updates,minimum_exposure=int(coverage.min()),maximum_exposure=int(coverage.max()),updated_at=utc_now()))
            print(json.dumps(dict(arm=args.arm,pass_number=epoch+1,updates=updates,validation_action_loss=validation['act'])),flush=True)
    atomic_torch_save(e.model.state_dict(),checkpoint/'lewam_best.pt') # "best" is the loader filename; endpoint is fixed120.
    reload_model=e.native.build_model(e.model_cfg).cuda();reload_model.load_state_dict(torch.load(checkpoint/'lewam_best.pt',weights_only=True),strict=True)
    assert state_hash(reload_model.state_dict())==state_hash(e.model.state_dict())
    summary=dict(**config,status='passed',passes=PASSES,updates=updates,examples=count,total_presentations=int(coverage.sum()),
                 minimum_exposure=int(coverage.min()),maximum_exposure=int(coverage.max()),order_hashes=orders,
                 checkpoint_sha256=file_sha256(checkpoint/'lewam_best.pt'),config_sha256=file_sha256(checkpoint/'lewam_config.json'),
                 final_state_sha256=state_hash(e.model.state_dict()),resume_sha256=file_sha256(checkpoint/'square_full.pt'),
                 gradient_stream_sha256=file_sha256(out/'gradients.jsonl'),seconds=time.monotonic()-tick,test_evaluated=False)
    atomic_json(out/'summary.json',summary);print(json.dumps(dict(status='passed',arm=args.arm,updates=updates)),flush=True)


if __name__=='__main__':main()
