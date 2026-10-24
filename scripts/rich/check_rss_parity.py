"""Discarded native/objective/gradient and paired-window checks; zero optimizer updates."""
from pathlib import Path
import argparse,json,os,sys,time
os.environ['CUBLAS_WORKSPACE_CONFIG']=':4096:8'
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
import numpy as np
from lewam.rich_supervision.rss_study import output_root
from lewam.rich_supervision.rss_fitting import ENGINEERING_DIR
from lewam.rich_supervision.provenance import atomic_json


def main():
    import torch
    from lewam.rich_supervision.rss_training import RSSExperiment,freeze_running_statistics,bn_state
    from lewam.rich_supervision.reproducibility import rng_scope,state_hash
    from lewam.rich_supervision.transforms import stable_seed
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--storage',type=Path,required=True);a=p.parse_args()
    root=output_root(a.storage);out=root/ENGINEERING_DIR;out.mkdir(parents=True,exist_ok=True)
    assert not (out/'parity.json').exists(),'Do not repeat completed engineering checks'
    tick=time.monotonic();m=RSSExperiment(a.storage,'D',7,1);e=m.e
    base_loader,extra_loader,order=m.loaders(0);base,meta=next(iter(base_loader));extra,smeta=next(iter(extra_loader))
    batch=tuple(torch.cat([x,y]) for x,y in zip(base,extra));assert batch[0].shape==(64,2,3,202,202)
    assert batch[2].shape==(64,10,7) and batch[4].shape==(64,1,3,202,202)
    initial={k:v.detach().clone() for k,v in e.model.state_dict().items()};initial_sha=state_hash(initial)
    e.model.train();freeze_running_statistics(e.model)
    with rng_scope(stable_seed(7,0,0,'rss-native'),'cuda'):
        native,terms,n=e.native.run_batch(batch,e.model,None,e.sigreg,e.cfg,'cuda',True)
    e.model.zero_grad(set_to_none=True);native.backward()
    native_gradients={k:p.grad.detach().clone() for k,p in e.model.named_parameters() if p.grad is not None}
    native_grad=state_hash(native_gradients)
    # Quantify native repeated-backward variability separately from objective drift.
    e.model.zero_grad(set_to_none=True)
    with rng_scope(stable_seed(7,0,0,'rss-native'),'cuda'):
        repeated,_,_=e.native.run_batch(batch,e.model,None,e.sigreg,e.cfg,'cuda',True)
    repeated.backward()
    repeated_gradients={k:p.grad.detach().clone() for k,p in e.model.named_parameters() if p.grad is not None}
    e.model.zero_grad(set_to_none=True)
    full,full_terms,n=m.objective(base,extra,0,0)
    assert full_terms['preserve']<1e-12 and abs(float(full.detach())-float(native.detach()))<1e-7
    full.backward();objective_grad=state_hash({k:p.grad for k,p in e.model.named_parameters() if p.grad is not None})
    objective_gradients={k:p.grad.detach().clone() for k,p in e.model.named_parameters() if p.grad is not None}
    assert native_gradients.keys()==objective_gradients.keys()==repeated_gradients.keys()
    comparisons={}
    for label,values in [('native_repeat',repeated_gradients),('objective',objective_gradients)]:
        rows=[]
        for key,reference in native_gradients.items():
            value=values[key];difference=(reference-value).abs()
            rows.append(dict(parameter=key,max_absolute=float(difference.max()),
                close=bool(torch.allclose(reference,value,atol=1e-6,rtol=1e-5)),
                normalized_max=float((difference/(1e-6+1e-5*reference.abs())).max())))
        comparisons[label]=dict(passed=all(r['close'] for r in rows),
            max_absolute=max(r['max_absolute'] for r in rows),
            max_normalized=max(r['normalized_max'] for r in rows),parameters=rows)
    atomic_json(out/'gradient_comparison.json',dict(atol=1e-6,rtol=1e-5,comparisons=comparisons,
        native_sha256=native_grad,objective_sha256=objective_grad,byte_identical=native_grad==objective_grad))
    assert all(r['passed'] for r in comparisons.values()),comparisons
    del native_gradients,repeated_gradients,objective_gradients
    assert all(p.grad is None or torch.isfinite(p.grad).all() for p in e.model.parameters())
    assert state_hash(bn_state(e.model))==m.initial_bn
    with torch.no_grad():e.model.action_out[-1].bias.add_(.01)
    e.model.zero_grad(set_to_none=True);preserve=m.preservation_loss(base,0,0)
    assert float(preserve)>1e-6;preserve.backward()
    assert e.model.action_out[-1].bias.grad.abs().sum()>0
    assert all(p.grad is None for p in m.teacher.parameters())
    e.model.load_state_dict(initial,strict=True);assert state_hash(e.model.state_dict())==initial_sha
    # Check the OTHER source's native history/action/future masks against actual arrays.
    from lewam.train.datasets import H5Frames,TrajectoryDataset,get_start_indices
    from lewam.rich_supervision.rss_training import Supplementary
    import h5py
    kind='reset';path=m.prepared/(kind+'.h5');selected=np.load(m.prepared/(kind+'_eligible_starts.npy'))
    with h5py.File(path,'r') as h:raw=np.asarray(h['action'])
    actions=((torch.from_numpy(raw).float()-torch.tensor(e.stats['action_mean']))/torch.tensor(e.stats['action_std'])).half()
    starts,first,terminal=get_start_indices(str(path),5);indices=torch.searchsorted(starts,torch.tensor(selected))
    other=TrajectoryDataset(H5Frames(str(path),'pixels'),actions,starts,first,terminal,indices,2,1,10,1,5,'none',10)
    inventory=json.loads((m.prepared/(kind+'_inventory.json')).read_text())
    cases=[(r['takeover_id'],np.searchsorted(selected,r['eligible_starts'])) for r in sorted(inventory,key=lambda r:r['takeover_id'])]
    sampler=Supplementary(other,cases,seed=7,epoch=0,steps=m.steps)
    assert [c[0] for c in cases]==[c[0] for c in m.cases]
    windows=[]
    for position in (0,1,15,16,500):
        left,lm=sampler[position]
        right,rm=__import__('lewam.rich_supervision.rss_training',fromlist=['Supplementary']).Supplementary(m.extra,m.cases,seed=7,epoch=0,steps=m.steps)[position]
        assert lm['case_id']==rm['case_id'] and torch.equal(lm['crop_offsets'],rm['crop_offsets'])
        for data,metadata,native_data in ((left,lm,other),(right,rm,m.extra)):
            row=metadata['row'];index=metadata['index'];terminal_distance=int(native_data.frames_to_terminal[native_data.possible_starts[index]])
            valid=min(10,terminal_distance);assert int(data[3].sum())==valid and data[5].bool().all()
            assert torch.equal(data[2][:valid],native_data.actions[row:row+valid])
            assert data[0].shape==(2,3,202,202) and data[4].shape==(1,3,202,202)
        windows.append(dict(position=position,case_id=lm['case_id'],reset_row=lm['row'],progress_row=rm['row']))
    # Time full forward/backward plus data loading, but make ZERO optimizer updates.
    measurements=[];profile_base,profile_extra,_=m.loaders(0)
    for j,((b,_),(x,_)) in enumerate(zip(profile_base,profile_extra)):
        if j==20:break
        start=time.monotonic();e.model.zero_grad(set_to_none=True)
        loss,_,_=m.objective(b,x,0,j);loss.backward();torch.cuda.synchronize()
        measurements.append(time.monotonic()-start)
    assert state_hash(e.model.state_dict())==initial_sha
    mean_seconds=float(np.mean(measurements[3:]))
    # Dataset fetch occurs before the timer; retain a separate end-to-end bound.
    profile_started=time.monotonic();sample_base,sample_extra,_=m.loaders(0)
    for j,((b,_),(x,_)) in enumerate(zip(sample_base,sample_extra)):
        if j==10:break
        e.model.zero_grad(set_to_none=True);loss,_,_=m.objective(b,x,0,j);loss.backward();torch.cuda.synchronize()
    end_to_end=(time.monotonic()-profile_started)/10
    profile=dict(update_compute_seconds=mean_seconds,update_with_data_seconds=end_to_end,
        projected_ten_pass_seconds_with_50percent_margin=end_to_end*m.steps*10*1.5+300,
        optimizer_updates=0,projection_is_estimate=True)
    atomic_json(out/'parity.json',dict(status='passed',native_loss=terms,objective_loss=full_terms,
        native_gradient_sha256=native_grad,objective_gradient_sha256=objective_grad,gradient_comparison=comparisons,gradient_atol=1e-6,gradient_rtol=1e-5,teacher_loss_after_perturbation=float(preserve),
        encoder_gradients_finite=True,bn_buffers_unchanged=True,teacher_gradients_absent=True,
        native_window_checks=windows,initial_state_sha256=initial_sha,optimizer_updates=0,
        deployable_checkpoints_saved=False,human_review_bypassed_for_fit=False,seconds=time.monotonic()-tick,
        profile=profile,throughput_scope='Discarded no-update gradient profile; actual fit remains gated'))
    print(json.dumps(dict(status='passed',optimizer_updates=0,seconds=time.monotonic()-tick)),flush=True)


if __name__=='__main__':main()
