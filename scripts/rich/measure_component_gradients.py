"""Bounded local TRAIN-only gradients; no policy optimizer or simulator actions."""
from pathlib import Path
import sys,os,json,time,hashlib
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
import numpy as np
from scripts.rich.research_program import write_new
from lewam.rich_supervision.provenance import file_sha256,utc_now
from lewam.rich_supervision.component_gradients import select_windows,parameter_group,compare_vectors
BASE=ROOT.parent/'artifacts/research_v2';OUT=BASE/'component_gradients_v1'


def main():
    OUT.mkdir(exist_ok=False);tick=time.monotonic()
    original=json.loads((BASE/'information_cache_contract_v1.json').read_text());pairs=select_windows(original)
    sources=['scripts/rich/measure_component_gradients.py','lewam/rich_supervision/component_gradients.py',
      'lewam/rich_supervision/research_models.py','lewam/rich_supervision/research_probes.py','lewam/models/lewam.py','lewam/models/encoders.py']
    contract=dict(run_id=OUT.name,created_at=utc_now(),pairs=pairs,batch_size=4,flow_seeds=[20261028,20261029],
      counts=dict(ordinary_windows=24,corrective_windows=24,paired_batches=6,flow_repeats=2,source_episodes=12),
      source_hashes={p:file_sha256(ROOT/p) for p in sources},
      input_hashes={str(p):file_sha256(p) for p in [BASE/'information_cache_contract_v1.json',BASE/'corrected_label_evidence_v2/labels.npz',BASE/'information_cache_output_v1/geometry.npz']},
      model_mode='eval, deterministic CUDA, frozen running buffers, no random crops; not dropout/train-mode replay',
      components=['action','world','regularization','geometry'],native_weights=dict(action=1.,world=1.,regularization=.04),
      geometry_head='Frozen ridge alpha100 on all 2220 corrected fit latent/geometry rows; standardized MSE, unit weight diagnostic only',
      no_audit_or_development_batches=True,policy_updates=0,simulator_actions=0,cloud_jobs=0,maximum_seconds=900)
    write_new(OUT/'contract.json',contract)
    import signal
    def timeout(*args):raise TimeoutError('Local 900s gradient scope exhausted')
    signal.signal(signal.SIGALRM,timeout);signal.alarm(900)
    try:run(original,pairs,contract)
    except Exception as exc:
        write_new(OUT/'failure.json',dict(error=f'{type(exc).__name__}: {exc}',seconds=time.monotonic()-tick,policy_updates=0,simulator_actions=0,cloud_jobs=0));raise
    finally:signal.alarm(0)
    write_new(OUT/'completion.json',dict(status='complete_local_component_gradients',seconds=time.monotonic()-tick,
      files={p.name:file_sha256(p) for p in OUT.iterdir() if p.is_file()},policy_updates=0,simulator_actions=0,cloud_jobs=0))


def run(original,pairs,contract):
    import h5py,torch
    from lewam.models.module import SIGReg
    from lewam.rich_supervision.research_models import ResearchLeWAM
    from lewam.rich_supervision.research_program import resolve_config
    from lewam.rich_supervision.research_probes import fit_ridge,predict
    from lewam.rich_supervision.reproducibility import state_hash
    from lewam.rich_supervision.square_runtime import SquareRuntime
    from lewam.train.datasets import TrajectoryDataset
    from lewam.train.utils import _IMG_MEAN,_IMG_STD
    torch.set_num_threads(4);torch.set_num_interop_threads(4);torch.manual_seed(20261028)
    torch.use_deterministic_algorithms(True);torch.backends.cudnn.benchmark=False;torch.backends.cudnn.deterministic=True
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    assert torch.cuda.is_available()
    assets=BASE/'information_cache_inputs_v1'
    for name in ['lewam_best.pt','lewam_config.json']:assert file_sha256(assets/name)==original['assets'][name]['sha256']
    cfg=json.loads((assets/'lewam_config.json').read_text());model=ResearchLeWAM(resolve_config(cfg,dict(id='gradient_reference'))).cuda().eval()
    model.native.load_state_dict(torch.load(assets/'lewam_best.pt',map_location='cpu',weights_only=True),strict=True);model.native.encoder.crop_size=None
    initial=state_hash(model.state_dict());sigreg=SIGReg().cuda();parameters=list(model.native.named_parameters())
    label_path=BASE/'corrected_label_evidence_v2/labels.npz'
    receipt=json.loads((ROOT/'experiments/rich_supervision/research_v2/corrected_label_evidence/corrected_label_evidence_v2/validation_v2.json').read_text())
    assert file_sha256(label_path)==receipt['files']['labels.npz']
    cache=BASE/'information_cache_output_v1';manifest=json.loads((cache/'geometry_manifest.json').read_text());assert file_sha256(cache/'geometry.npz')==manifest['arrays_sha256']
    with np.load(label_path) as z:
      keep=z['partitions']=='fit';identities=list(zip(z['episode_ids'][keep],z['case_ids'][keep],z['steps'][keep]));target=z['geometry'][keep].astype(float)
    assert len(identities)==2220 and len(set(identities))==2220
    targets=dict(zip(identities,target));fit_episodes=set(original['split']['partitions']['fit'])
    with np.load(cache/'geometry.npz') as z:
      index={k:i for i,k in enumerate(zip(z['episode_ids'],z['case_ids'],z['steps']))}
      features=z['latent'][[index[k] for k in identities]].astype(float)
    head=fit_ridge(features,target,np.ones_like(target,bool),100.)
    np.savez_compressed(OUT/'geometry_readout.npz',**{k:v for k,v in head.items() if isinstance(v,np.ndarray)})
    head_t={k:torch.tensor(v,dtype=torch.float32,device='cuda') for k,v in head.items() if isinstance(v,np.ndarray)}
    # Report train readout fit quality only; no development selection or policy training.
    write_new(OUT/'geometry_readout.json',dict(alpha=100,fit_rows=2220,fit_episodes=len(fit_episodes),
       standardized_fit_mse=float(np.mean(((predict(head,features)-target)/head['ys'])**2)),frozen=True))
    mean=torch.tensor(cfg['action_mean']);std=torch.tensor(cfg['action_std']);loaded=[]
    dataset=ROOT.parent/'artifacts/square/source/demo_v15.hdf5';assert file_sha256(dataset)==original['dataset_sha256']
    with h5py.File(dataset,'r') as raw:
      runtime=SquareRuntime(json.loads(raw['data'].attrs['env_args']))
      try:
       for pair in pairs:
        for source in ['ordinary','corrective']:
         row=pair[source];assert row['partition']=='fit' and row['episode_id'] in fit_episodes
         demo=raw['data'][row['episode_id']];runtime.reset(demo.attrs['model_file'],demo['states'][0])
         if source=='ordinary': states=np.asarray(demo['states']);actions=np.asarray(demo['actions']);pixels=None
         else:
          info=original['corrections'][row['case_id']];assert row['step']>=info['takeover_step']
          path=assets/(row['case_id']+'.npz');assert file_sha256(path)==info['trace_sha256']
          with np.load(path) as trace:
           actions=np.concatenate([trace['actions'],np.zeros((1,7),np.float32)]);states=np.concatenate([trace['states'],trace['post_states'][-1:]]);pixels=trace['pixels']
         start=row['step'];n=len(actions);frame_rows=[max(0,start-1),start,start+5];images={}
         for t in frame_rows:
          if source=='ordinary':runtime.restore(states[t]);image=runtime.image()
          else:image=pixels[t]
          images[t]=torch.from_numpy(np.ascontiguousarray(image[11:213,11:213])).permute(2,0,1).contiguous()
         class Frames:
          def __getitem__(self,indices):return torch.stack([images[int(i)] for i in indices])
         normalized=((torch.from_numpy(actions).float()-mean)/std).half()
         data=TrajectoryDataset(Frames(),normalized,torch.tensor([start]),torch.tensor([0]),torch.tensor([n-1-start]),torch.tensor([0]),2,1,10,1,5,'none',10)
         batch=data[0];assert len(batch)==8
         torch.testing.assert_close(batch[0],torch.stack([images[max(0,start-1)],images[start]]),rtol=0,atol=0)
         assert int(batch[3].sum())==min(10,n-1-start)
         geometry=targets[(row['episode_id'],row['case_id'],start)]
         runtime.restore(states[start]);np.testing.assert_allclose(runtime.geometry(),geometry,atol=1e-6,rtol=0)
         # Verify freshly encoded current RGB agrees with the hash-bound cached feature.
         im=(batch[0][-1:].float().cuda()/255-_IMG_MEAN.cuda())/_IMG_STD.cuda()
         with torch.no_grad():latent=model.native.encode(im)[0].cpu().numpy()
         cached=features[identities.index((row['episode_id'],row['case_id'],start))]
         np.testing.assert_allclose(latent,cached,atol=3e-5,rtol=1e-5)
         loaded.append((source,batch,geometry,row))
      finally:runtime.close()
    write_new(OUT/'data_checks.json',dict(rows=len(loaded),source_hash_verified=True,geometry_alignment=True,
       native_tuple_alignment=True,current_latent_cache_parity=True,post_takeover_only_corrective=True,policy_updates=0,simulator_actions=0))
    grouped={name:[r for r in loaded if r[0]==name] for name in ['ordinary','corrective']}
    group_names=sorted(set(parameter_group(n) for n,p in parameters));results=[]
    for batch_id in range(6):
     for seed in contract['flow_seeds']:
      vectors={};losses={};rng_end={}
      for source in ['ordinary','corrective']:
       rows=grouped[source][batch_id*4:(batch_id+1)*4];native=[torch.stack([r[1][i] for r in rows]).cuda() for i in range(8)]
       norm=lambda x:(x.float()/255-_IMG_MEAN.cuda())/_IMG_STD.cuda()
       batch=dict(images=norm(native[0]).unsqueeze(1),history_pad=native[1],actions=native[2],action_valid=native[3],future_images=norm(native[4]).unsqueeze(1),future_valid=native[5])
       captured=[];hook=model.native.encoder.register_forward_hook(lambda m,x,y:captured.append(y))
       torch.manual_seed(seed)
       try:_,terms=model.loss_terms(batch,sigreg=sigreg)
       finally:hook.remove()
       assert len(captured)==1
       latent=captured[0][:8].reshape(4,2,-1)[:,-1]
       predicted=(latent-head_t['xm'])/head_t['xs']@head_t['weights']+head_t['bias']
       geometry=torch.tensor(np.stack([r[2] for r in rows]),device='cuda',dtype=torch.float32)
       terms['geometry']=((predicted-(geometry-head_t['ym'])/head_t['ys'])**2).mean()
       rng_end[source]=hashlib.sha256(torch.cuda.get_rng_state().numpy().tobytes()).hexdigest()
       for key,loss in terms.items():
        assert torch.isfinite(loss);losses[source+'_'+key]=float(loss.detach())
        gradients=torch.autograd.grad(loss,[p for _,p in parameters],retain_graph=True,allow_unused=True)
        vectors[source+'_'+key]={group:np.concatenate([(g.detach().cpu().double().numpy().ravel() if g is not None else np.zeros(p.numel())) for (name,p),g in zip(parameters,gradients) if parameter_group(name)==group]) for group in group_names}
       del terms,captured,gradients,latent,predicted
      assert rng_end['ordinary']==rng_end['corrective']
      for source in ['ordinary','corrective']:
       vectors[source+'_native']={g:vectors[source+'_action'][g]+vectors[source+'_world'][g]+.04*vectors[source+'_regularization'][g] for g in group_names}
       losses[source+'_native']=losses[source+'_action']+losses[source+'_world']+.04*losses[source+'_regularization']
      comparisons=[('ordinary_action','corrective_action'),('ordinary_native','corrective_native')]
      for source in ['ordinary','corrective']:
       comparisons.extend([(source+'_action',source+'_'+component) for component in ['world','regularization','geometry']])
       comparisons.append((source+'_native',source+'_geometry'))
      metrics={left+'__'+right:{g:compare_vectors(vectors[left][g],vectors[right][g]) for g in group_names} for left,right in comparisons}
      results.append(dict(batch=batch_id,seed=seed,source_kind='shared_success' if batch_id<3 else 'progress_only',losses=losses,comparisons=metrics,matched_rng_end=rng_end))
      write_new(OUT/f'batch_{batch_id}_seed_{seed}.json',results[-1]);print(f'Completed batch {batch_id} seed {seed}',flush=True)
      del vectors
    assert state_hash(model.state_dict())==initial and all(p.grad is None for _,p in parameters)
    write_new(OUT/'results.json',dict(measurements=results,source_state_sha256=initial,final_state_sha256=state_hash(model.state_dict()),
      policy_updates=0,simulator_actions=0,cloud_jobs=0,parameter_grad_buffers_untouched=True,
      limitations=['12 selected fit episodes; no held-out efficacy','Two flow draws per batch are not independent source samples','Eval mode, no optimizer displacement; cosine is not causal task interference','Geometry head is fit-only frozen ridge on source latents, not the historical auxiliary head']))

if __name__=='__main__':main()
