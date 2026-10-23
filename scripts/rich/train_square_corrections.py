"""Twenty complete anchor passes with matched extra batches and resumable boundaries."""
from pathlib import Path
import argparse,json,os,sys,time
os.environ['CUBLAS_WORKSPACE_CONFIG']=':4096:8'
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
import numpy as np
from lewam.rich_supervision.square_corrections import *
from lewam.rich_supervision.provenance import atomic_json,file_sha256,utc_now

def main():
    import torch
    from lewam.rich_supervision.square_correction_training import Matched,concatenate
    from lewam.rich_supervision.reproducibility import rng_scope,atomic_torch_save,rng_state,restore_rng,state_hash
    from lewam.rich_supervision.transforms import stable_seed
    p=argparse.ArgumentParser();p.add_argument('--storage',type=Path,required=True);p.add_argument('--arm',choices=['control','corrective'],required=True);a=p.parse_args()
    root=output_root(a.storage);assert json.loads((root/'parity/summary.json').read_text())['status']=='passed'
    out=root/'fits'/a.arm;out.mkdir(parents=True,exist_ok=True);checkpoint=checkpoint_root(a.storage,a.arm);checkpoint.mkdir(parents=True,exist_ok=True)
    m=Matched(a.storage,a.arm);e=m.e;count=len(e.datasets['train']);assert count==17180
    resume=checkpoint/'continuation.pt';coverage=np.zeros(count,np.uint16);supplementary=np.zeros(len(m.extra),np.uint32)
    history=[];orders=[];updates=0;begin=0;tick=time.monotonic();initial=state_hash(e.model.state_dict())
    if resume.exists():
        saved=torch.load(resume,map_location='cpu',weights_only=False)
        assert saved['source_weights_sha256']==SOURCE_SHA and saved['prepared_sha256']==file_sha256(root/'prepared/manifest.json')
        e.model.load_state_dict(saved['model'],strict=True);m.optimizer.load_state_dict(saved['optimizer']);restore_rng(saved['rng'])
        coverage=saved['coverage'];supplementary=saved['supplementary'];history=saved['history'];orders=saved['orders'];updates=saved['updates'];begin=saved['pass_number']
        assert len(history)==begin and np.all(coverage==begin) and updates==begin*m.steps
        atomic_json(out/f'resume_at_pass_{begin}.json',dict(created_at=utc_now(),completed_passes=begin,verified_boundary_sha256=file_sha256(resume),
            partial_pass_compute='Discarded; preserved in attempt logs, not counted as retained updates'))
    atomic_json(checkpoint/'lewam_config.json',e.model_cfg);assert file_sha256(checkpoint/'lewam_config.json')==CONFIG_SHA
    atomic_json(out/'run_config.json',dict(arm=a.arm,source_weights_sha256=SOURCE_SHA,source_config_sha256=CONFIG_SHA,
        initial_state_sha256=initial,prepared_sha256=file_sha256(root/'prepared/manifest.json'),fit_seed=FIT_SEED,passes=PASSES,
        anchor_batch=ANCHOR_BATCH,extra_batch=EXTRA_BATCH,anchor_starts=count,supplementary_starts=len(m.extra),steps_per_pass=m.steps,
        all_native_parameters_trainable=all(p.requires_grad for p in e.model.parameters()),normalization='unchanged source TRAIN statistics',test_access=False))
    for epoch in range(begin,PASSES):
        base_loader,extra_loader,order,extra_indices=m.loaders(epoch);seen=0;sums={};visited=[];e.model.train();phase=time.monotonic()
        for step,((base,meta),(extra,_)) in enumerate(zip(base_loader,extra_loader)):
            rate=1e-5*min(1.,(epoch*m.steps+step+1)/(2*m.steps));m.optimizer.param_groups[0]['lr']=rate
            m.optimizer.zero_grad(set_to_none=True);batch=concatenate(base,extra)
            with rng_scope(stable_seed(FIT_SEED,epoch,step,'square-correction-native'),'cuda'):
                loss,terms,n=e.native.run_batch(batch,e.model,None,e.sigreg,e.cfg,'cuda',True)
            loss.backward();norm=torch.nn.utils.clip_grad_norm_(e.model.parameters(),1.,error_if_nonfinite=True);m.optimizer.step()
            assert np.isfinite([*terms.values(),float(norm)]).all();updates+=1;seen+=len(meta['row']);visited.extend(meta['row'].tolist())
            for k,v in terms.items():sums[k]=sums.get(k,0)+v*n
            if step%60==0:
                atomic_json(out/'progress.json',dict(active_pass=epoch+1,updates=updates,anchor_rows_this_pass=seen,total_anchor_rows=count,updated_at=utc_now()))
                print(json.dumps(dict(arm=a.arm,pass_number=epoch+1,batch=step,updates=updates,act=terms['act'])),flush=True)
        assert seen==count and len(set(visited))==count
        expected=e.datasets['train'].frame_starts[e.datasets['train'].possible_starts].numpy()[order]
        assert np.array_equal(visited,expected)
        coverage+=1;np.add.at(supplementary,extra_indices,1);assert np.all(coverage==epoch+1)
        orders.append(__import__('hashlib').sha256(np.asarray(visited,np.int64).tobytes()).hexdigest())
        validation=m.validate();history.append(dict(pass_number=epoch+1,updates=updates,training={k:v/(count+m.steps*EXTRA_BATCH) for k,v in sums.items()},
            validation=validation,anchor_rows=count,supplementary_rows=m.steps*EXTRA_BATCH,minimum_extra_exposure=int(supplementary.min()),
            learning_rate=rate,seconds=time.monotonic()-phase))
        atomic_torch_save(dict(model=e.model.state_dict(),optimizer=m.optimizer.state_dict(),rng=rng_state(),coverage=coverage,supplementary=supplementary,
            history=history,orders=orders,pass_number=epoch+1,updates=updates,source_weights_sha256=SOURCE_SHA,prepared_sha256=file_sha256(root/'prepared/manifest.json')),resume)
        if epoch+1 in (10,20):atomic_torch_save(e.model.state_dict(),checkpoint/f'pass_{epoch+1}.pt')
        atomic_json(out/'history.json',history)
        atomic_json(out/'progress.json',dict(completed_passes=epoch+1,updates=updates,minimum_anchor_exposure=int(coverage.min()),minimum_extra_exposure=int(supplementary.min()),updated_at=utc_now()))
        print(json.dumps(dict(arm=a.arm,completed_pass=epoch+1,validation_act=validation['act'])),flush=True)
    assert updates==PASSES*m.steps and coverage.min()==coverage.max()==PASSES and supplementary.min()>=10
    reload=e.native.build_model(e.model_cfg);reload.load_state_dict(torch.load(checkpoint/'pass_20.pt',map_location='cpu',weights_only=True),strict=True)
    assert state_hash(reload.state_dict())==state_hash(e.model.state_dict())
    np.save(out/'anchor_coverage.npy',coverage);np.save(out/'supplementary_coverage.npy',supplementary)
    atomic_json(out/'summary.json',dict(status='passed',arm=a.arm,passes=PASSES,updates=updates,minimum_anchor_exposure=int(coverage.min()),maximum_anchor_exposure=int(coverage.max()),
        minimum_extra_exposure=int(supplementary.min()),maximum_extra_exposure=int(supplementary.max()),anchor_presentations=int(coverage.sum()),extra_presentations=int(supplementary.sum()),
        order_hashes=orders,source_sha256=SOURCE_SHA,config_sha256=CONFIG_SHA,initial_state_sha256=initial,final_state_sha256=state_hash(e.model.state_dict()),
        checkpoints={str(k):file_sha256(checkpoint/f'pass_{k}.pt') for k in (10,20)},seconds=time.monotonic()-tick,test_access=False))
if __name__=='__main__':main()
