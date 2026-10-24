"""Gated, matched ordinary-data passes; fixed checkpoints at2/5/10."""
from pathlib import Path
import argparse,json,os,sys,time,hashlib
os.environ['CUBLAS_WORKSPACE_CONFIG']=':4096:8'
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
import numpy as np
from lewam.rich_supervision.rss_study import output_root,RUN_ID
from lewam.rich_supervision.rss_fitting import *
from lewam.rich_supervision.provenance import atomic_json,file_sha256,utc_now


def main():
    import torch
    from lewam.rich_supervision.rss_training import RSSExperiment,bn_state
    from lewam.rich_supervision.rss_gates import require_fitting
    from lewam.rich_supervision.square_corrections import SOURCE_SHA,CONFIG_SHA
    from lewam.rich_supervision.reproducibility import atomic_torch_save,state_hash,rng_state,restore_rng,rng_scope
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--storage',type=Path,required=True)
    p.add_argument('--arm',choices=ARMS,required=True);p.add_argument('--seed',type=int,choices=FIT_SEEDS,required=True)
    p.add_argument('--weight',type=int,default=0);p.add_argument('--passes',type=int,choices=DURATIONS,default=10)
    a=p.parse_args();evaluation_manifest_sha=require_fitting(a.storage);key=fit_key(a.arm,a.seed,a.weight)
    root=output_root(a.storage);out=root/'fits'/key;out.mkdir(parents=True,exist_ok=True)
    assert not (out/'summary.json').exists(),'Never retrain a completed fit'
    m=RSSExperiment(a.storage,a.arm,a.seed,a.weight);e=m.e
    checkpoint=a.storage/'checkpoints'/('rss_'+RUN_ID)/key;checkpoint.mkdir(parents=True,exist_ok=True)
    atomic_json(checkpoint/'lewam_config.json',e.model_cfg);assert file_sha256(checkpoint/'lewam_config.json')==CONFIG_SHA
    count=len(e.datasets['train']);coverage=np.zeros(count,np.uint16);extra=np.zeros(len(m.extra),np.uint32);cases=np.zeros(len(m.cases),np.uint32)
    updates=0;begin=0;history=[];orders=[];resume=checkpoint/'continuation.pt';tick=time.monotonic()
    if resume.exists():
        saved=torch.load(resume,map_location='cpu',weights_only=False)
        assert saved['source_sha256']==SOURCE_SHA and saved['prepared_sha256']==file_sha256(m.prepared/'manifest.json')
        assert saved['fit_key']==key and saved['evaluation_manifest_sha256']==evaluation_manifest_sha
        e.model.load_state_dict(saved['model'],strict=True);m.optimizer.load_state_dict(saved['optimizer']);restore_rng(saved['rng'])
        coverage=saved['coverage'];extra=saved['extra'];cases=saved['cases'];history=saved['history'];orders=saved['orders'];updates=saved['updates'];begin=saved['passes']
        assert np.all(coverage==begin) and updates==begin*m.steps
    atomic_json(out/'run_config.json',dict(fit_key=key,arm=a.arm,seed=a.seed,weight=a.weight,passes=a.passes,
        source_sha256=SOURCE_SHA,source_config_sha256=CONFIG_SHA,initial_state_sha256=m.initial_state,
        prepared_sha256=file_sha256(m.prepared/'manifest.json'),evaluation_manifest_sha256=evaluation_manifest_sha,
        source_bn_sha256=m.initial_bn,bn_running_statistics='frozen source; affine parameters trainable',
        anchor_batch=BASE_BATCH,supplementary_batch=EXTRA_BATCH,steps_per_pass=m.steps,
        preservation='deterministic deployment-mode flow prediction on ordinary TRAIN observations only',
        balanced_control='IWR-style equal group-mass native action/world MSE; joint SIGReg unchanged; not published policy reproduction'))
    for epoch in range(begin,a.passes):
        base_loader,extra_loader,order=m.loaders(epoch);seen=[];sums={};presentations=0;phase=time.monotonic()
        for step,((base,meta),(supp,smeta)) in enumerate(zip(base_loader,extra_loader)):
            rate=1e-5*min(1.,(epoch*m.steps+step+1)/(2*m.steps))
            m.optimizer.param_groups[0]['lr']=rate;m.optimizer.zero_grad(set_to_none=True)
            loss,terms,n=m.objective(base,supp,epoch,step);assert torch.isfinite(loss)
            loss.backward();norm=torch.nn.utils.clip_grad_norm_(e.model.parameters(),1.,error_if_nonfinite=True);m.optimizer.step()
            assert np.isfinite([*terms.values(),float(norm)]).all()
            seen.extend(meta['row'].tolist());np.add.at(extra,smeta['index'].numpy(),1);np.add.at(cases,smeta['case'].numpy(),1)
            for k,v in terms.items():sums[k]=sums.get(k,0)+v*n
            presentations+=n;updates+=1
            if step%60==0:
                atomic_json(out/'progress.json',dict(active_pass=epoch+1,updates=updates,anchor_rows_this_pass=len(seen),updated_at=utc_now()))
                print(json.dumps(dict(fit=key,pass_number=epoch+1,step=step,act=terms['act'],preserve=terms['preserve'])),flush=True)
        expected=e.datasets['train'].frame_starts[e.datasets['train'].possible_starts].numpy()[order]
        assert np.array_equal(seen,expected) and len(seen)==len(set(seen))==count
        coverage+=1;assert np.all(coverage==epoch+1) and int(cases.max()-cases.min())<=1
        assert state_hash(bn_state(e.model))==m.initial_bn,'Source BN buffers changed'
        assert m.teacher is None or all(p.grad is None for p in m.teacher.parameters())
        orders.append(hashlib.sha256(np.asarray(seen,np.int64).tobytes()).hexdigest())
        # Legacy offline validation is diagnostic only; selection uses fresh native rollouts.
        e.model.eval();validation={};validation_n=0
        with torch.no_grad():
            for j,(batch,_) in enumerate(e.loader('validation',0)[0]):
                with rng_scope(stable_seed(20261024,j,'rss-legacy-validation'),'cuda'):
                    _,terms,n=e.native.run_batch(batch,e.model,None,e.sigreg,e.cfg,'cuda',False)
                for k,v in terms.items():validation[k]=validation.get(k,0)+v*n
                validation_n+=n
        history.append(dict(pass_number=epoch+1,updates=updates,training={k:v/presentations for k,v in sums.items()},
            legacy_validation={k:v/validation_n for k,v in validation.items()},validation_used_for_selection=False,
            ordinary_presentations=count,supplementary_presentations=m.steps*EXTRA_BATCH,
            unique_supplementary_starts_seen=int((extra>0).sum()),minimum_case_exposure=int(cases.min()),maximum_case_exposure=int(cases.max()),
            maximum_window_exposure=int(extra.max()),learning_rate=rate,seconds=time.monotonic()-phase))
        atomic_torch_save(dict(fit_key=key,model=e.model.state_dict(),optimizer=m.optimizer.state_dict(),rng=rng_state(),
            coverage=coverage,extra=extra,cases=cases,history=history,orders=orders,updates=updates,passes=epoch+1,
            source_sha256=SOURCE_SHA,prepared_sha256=file_sha256(m.prepared/'manifest.json'),evaluation_manifest_sha256=evaluation_manifest_sha),resume)
        if epoch+1 in DURATIONS:atomic_torch_save(e.model.state_dict(),checkpoint/f'pass_{epoch+1}.pt')
        atomic_json(out/'history.json',history)
    np.save(out/'anchor_coverage.npy',coverage);np.save(out/'supplementary_coverage.npy',extra);np.save(out/'case_coverage.npy',cases)
    atomic_json(out/'summary.json',dict(status='passed',fit_key=key,arm=a.arm,seed=a.seed,weight=a.weight,passes=a.passes,
        updates=updates,initial_state_sha256=m.initial_state,final_state_sha256=state_hash(e.model.state_dict()),
        config_sha256=CONFIG_SHA,source_sha256=SOURCE_SHA,source_bn_sha256=m.initial_bn,
        prepared_sha256=file_sha256(m.prepared/'manifest.json'),evaluation_manifest_sha256=evaluation_manifest_sha,
        order_hashes=orders,anchor_presentations=int(coverage.sum()),minimum_anchor_exposure=int(coverage.min()),maximum_anchor_exposure=int(coverage.max()),
        extra_presentations=int(extra.sum()),unique_supplementary_starts_seen=int((extra>0).sum()),maximum_window_exposure=int(extra.max()),
        minimum_case_exposure=int(cases.min()),maximum_case_exposure=int(cases.max()),
        checkpoints={str(n):file_sha256(checkpoint/f'pass_{n}.pt') for n in DURATIONS if n<=a.passes},seconds=time.monotonic()-tick,test_access=False))


if __name__=='__main__':main()
