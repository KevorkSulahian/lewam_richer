"""Native model, fixed normalization and repeatable loss/gradient preflight."""
from pathlib import Path
import argparse,json,os,sys
os.environ['CUBLAS_WORKSPACE_CONFIG']=':4096:8'
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
import numpy as np
from lewam.rich_supervision.square_corrections import *
from lewam.rich_supervision.provenance import atomic_json,file_sha256

def main():
    import torch
    from lewam.rich_supervision.square_correction_training import Matched,concatenate
    from lewam.rich_supervision.reproducibility import rng_scope,state_hash
    p=argparse.ArgumentParser();p.add_argument('--storage',type=Path,required=True);a=p.parse_args()
    root=output_root(a.storage);out=root/'parity';out.mkdir(parents=True,exist_ok=True);receipts=[];base_reference=None;shared=None
    for arm in ('control','corrective'):
        m=Matched(a.storage,arm,experiment=shared);e=m.e;shared=e;base_loader,extra_loader,order,extra_indices=m.loaders(0)
        base,meta=next(iter(base_loader));extra,_=next(iter(extra_loader));batch=concatenate(base,extra)
        if base_reference is None:base_reference=tuple(t.clone() for t in base)
        else:assert all(torch.equal(a,b) for a,b in zip(base_reference,base))
        assert len(batch)==8 and batch[0].shape==(64,2,3,202,202) and batch[2].shape==(64,10,7)
        assert batch[4].shape==(64,1,3,202,202) and batch[5].bool().all()
        assert torch.isfinite(batch[2]).all() and torch.isin(batch[3],torch.tensor([0.,1.])).all()
        initial=state_hash(e.model.state_dict());initial_state={k:v.detach().clone() for k,v in e.model.state_dict().items()};runs=[];gradients=[]
        for _ in range(2):
            e.model.load_state_dict(initial_state,strict=True);e.model.train();m.optimizer.zero_grad(set_to_none=True)
            with rng_scope(777,'cuda'):
                loss,terms,n=e.native.run_batch(batch,e.model,None,e.sigreg,e.cfg,'cuda',True)
            loss.backward();assert n==64 and torch.isfinite(loss)
            gradients.append(state_hash({k:p.grad for k,p in e.model.named_parameters() if p.grad is not None}));runs.append(terms)
            grads=[p.grad for p in e.model.encoder.parameters() if p.grad is not None]
            assert grads and all(torch.isfinite(g).all() for g in grads) and sum(float(g.square().sum()) for g in grads)>0
        assert runs[0]==runs[1] and gradients[0]==gradients[1]
        e.model.load_state_dict(initial_state,strict=True);assert state_hash(e.model.state_dict())==initial
        receipts.append(dict(arm=arm,source_state_sha256=initial,gradient_sha256=gradients[0],terms=runs[0],
            anchor_rows=meta['row'].tolist(),extra_starts=len(m.extra),steps_per_pass=m.steps,trainable_parameters=sum(p.numel() for p in e.model.parameters() if p.requires_grad)))
        del m,batch,initial_state;torch.cuda.empty_cache()
    assert receipts[0]['source_state_sha256']==receipts[1]['source_state_sha256']
    atomic_json(out/'summary.json',dict(status='passed',arms=receipts,source_weights_sha256=SOURCE_SHA,source_config_sha256=CONFIG_SHA,
        prepared_sha256=file_sha256(root/'prepared/manifest.json'),identical_anchor_batch=True,repeatable_native_loss_and_gradients=True,new_optimizer_updates=0,test_access=False))
if __name__=='__main__':main()
