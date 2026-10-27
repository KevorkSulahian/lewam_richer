"""Fixed-probe development subgroup audit; preserve prior pooled results."""
from pathlib import Path
import sys,os,json,time
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
import numpy as np
from scripts.rich.research_program import write_new
from lewam.rich_supervision.provenance import file_sha256
from lewam.rich_supervision.research_probes import fit_ridge,fit_mlp,predict,normalization,episode_errors,paired_interval

BASE=ROOT.parent/'artifacts/research_v2'
OUT=BASE/'action_transition_v2'

def temporal_group(step,takeover):
    return 'prefix' if step<takeover else 'onset_0_10' if step<=takeover+10 else 'continuation'

def main():
    OUT.mkdir(exist_ok=False)
    cache=BASE/'information_cache_output_v1';contract=json.loads((BASE/'information_cache_contract_v1.json').read_text())
    old=json.loads((BASE/'incremental_action_v1/results.json').read_text())
    write_new(OUT/'contract.json',dict(scope='development only; fixed previously selected probes, no search',
      temporal='prefix < takeover; onset takeover through takeover+10 inclusive; continuation thereafter',
      transition='any native physical-stage change in [t-2,t+2], clamped to saved trace bounds',
      sharp_change='action-change norm in fit-standardized coordinates above fit 75th percentile',
      models=['transformer0 residual ridge alpha100','previous residual ridge alpha100','previous absolute MLP64 seed7 epochs200'],
      model_reconstruction='Prior run retained errors but not weights; reconstruct only these three and require per-episode score parity',
      source_sha256=file_sha256(__file__),source_cache_contract_sha256=file_sha256(BASE/'information_cache_contract_v1.json'),
      audit_rows_scored=0,policy_updates=0,cloud_jobs=0))
    m=json.loads((cache/'corrective_action_manifest.json').read_text());assert file_sha256(cache/m['arrays'])==m['arrays_sha256']
    split=json.loads((cache/'split.json').read_text());assert file_sha256(cache/'split.json')==m['split_file_sha256']
    with np.load(cache/m['arrays']) as a:
      keep=np.isin(a['episode_ids'],split['partitions']['fit']+split['partitions']['development'])
      ep=a['episode_ids'][keep];cases=a['case_ids'][keep];steps=a['steps'][keep]
      y=a['targets'][keep].astype(float);prev=a['previous_targets'][keep].astype(float);valid=a['valid'][keep];x=a['transformer_0'][keep]
    fit=np.isin(ep,split['partitions']['fit']);dev=~fit
    _,_,_,scale=normalization(prev[fit],y[fit],valid[fit])
    models={'visual':fit_ridge(np.c_[prev[fit],x[fit]],y[fit]-prev[fit],valid[fit],100),
            'matched':fit_ridge(prev[fit],y[fit]-prev[fit],valid[fit],100),
            'history':fit_mlp(prev[fit],y[fit],valid[fit])}
    predictions={'visual':predict(models['visual'],np.c_[prev[dev],x[dev]])+prev[dev],
                 'matched':predict(models['matched'],prev[dev])+prev[dev],
                 'history':predict(models['history'],prev[dev]),'persistence':prev[dev]}
    for key,feature,kind,obj in [('visual','transformer_0','ridge','residual'),('matched','previous_only','ridge','residual'),('history','previous_only','mlp','absolute')]:
      expected=next(r for r in old['results'] if r['feature']==feature and r['kind']==kind and r['objective']==obj)
      actual=episode_errors(predictions[key],y[dev],valid[dev],ep[dev],scale)
      assert set(actual)==set(expected['per_episode'])
      assert max(abs(actual[e]-expected['per_episode'][e]) for e in actual)<1e-10
    np.savez_compressed(OUT/'predictions.npz',episode_ids=ep[dev],case_ids=cases[dev],steps=steps[dev],targets=y[dev],valid=valid[dev],scale=scale,**predictions)
    # Save readout parameters, never a deployable LeWAM checkpoint.
    flat={}
    for key,model in models.items():
      for name,value in model.items():
        if name=='params':
          for i,v in enumerate(value):flat[f'{key}_param_{i}']=v
        elif isinstance(value,np.ndarray):flat[f'{key}_{name}']=value
    np.savez_compressed(OUT/'readout_parameters.npz',**flat)
    change=np.linalg.norm((y-prev)/scale,axis=1);threshold=float(np.quantile(change[fit],.75))
    labels=reconstruct(contract,cases[dev],steps[dev])
    errors={k:np.mean(((v-y[dev])/scale)**2,axis=1) for k,v in predictions.items()}
    groups={'all':np.ones(dev.sum(),bool)}
    cuts={
      'source':np.array(['shared_success' if contract['corrections'][c]['joint_success'] else 'progress_only' for c in cases[dev]]),
      'temporal':np.array([temporal_group(int(s),contract['corrections'][c]['takeover_step']) for c,s in zip(cases[dev],steps[dev])]),
      'physical':np.array(['transition' if r['transition'] else 'stable' for r in labels]),
      'action_change':np.where(change[dev]>threshold,'sharp','smooth')}
    post=cuts['temporal']!='prefix';groups['post_takeover']=post
    for family,values in cuts.items():
      for value in sorted(set(values)):
        groups[f'{family}/{value}']=values==value
        if family!='temporal':groups[f'post/{family}/{value}']=(values==value)&post
    results={}
    for key,mask in groups.items():
      episode_values={str(e):{k:float(v[mask & (ep[dev]==e)].mean()) for k,v in errors.items()} for e in sorted(set(ep[dev][mask]))}
      means={k:float(np.mean([r[k] for r in episode_values.values()])) for k in errors} if episode_values else {}
      delta=[r['history']-r['visual'] for r in episode_values.values()]
      results[key]=dict(rows=int(mask.sum()),episodes=len(episode_values),cases=len(set(cases[dev][mask])),mse=means,
        episode_values=episode_values,history_minus_visual_interval=paired_interval(delta) if len(delta)>1 else None,
        episodes_visual_better=int(np.sum(np.array(delta)>0)),sparse=len(episode_values)<10)
    write_new(OUT/'labels.json',dict(rows=labels,fit_action_change_threshold=threshold))
    write_new(OUT/'results.json',dict(groups=results,score_parity_tolerance=1e-10,audit_rows_scored=0,
      policy_updates=0,simulator_actions=0,cloud_jobs=0,limitations=['Development-selected probes; subgroup intervals descriptive, no multiple-testing correction','Sparse transition strata; no fresh audit','One-step action readouts, not control success']))
    print(json.dumps({k:{x:v for x,v in r.items() if x!='episode_values'} for k,r in results.items()},indent=2))

def reconstruct(contract,cases,steps):
    import h5py
    from lewam.rich_supervision.square_runtime import SquareRuntime
    from lewam.rich_supervision.square_corrections import task_parts
    dataset=ROOT.parent/'artifacts/square/source/demo_v15.hdf5'
    assert file_sha256(dataset)==contract['dataset_sha256']
    output={}
    with h5py.File(dataset,'r') as raw:
      runtime=SquareRuntime(json.loads(raw['data'].attrs['env_args']))
      try:
        for case in sorted(set(cases)):
          info=contract['corrections'][case];path=BASE/'information_cache_inputs_v1'/f'{case}.npz'
          assert file_sha256(path)==info['trace_sha256']
          source=raw['data'][info['episode_id']]
          runtime.reset(source.attrs['model_file'],source['states'][0])
          _,_,nut_id,_,nut=task_parts(runtime.env.env)
          initial_height=float(runtime.env.env.sim.data.body_xpos[nut_id][2])
          with np.load(path) as trace: states=np.concatenate([trace['states'],trace['post_states'][-1:]])
          sample_steps=steps[cases==case];needed=sorted({max(0,min(len(states)-1,int(t)+offset)) for t in sample_steps for offset in range(-2,3)})
          stages={}
          for t in needed:
            runtime.restore(states[t]);task=runtime.env.env
            grasp=bool(task._check_grasp(task.robots[0].gripper,nut.contact_geoms))
            raised=grasp and float(task.sim.data.body_xpos[nut_id][2])-initial_height>=.04
            stage=3 if task._check_success() else 2 if raised else 1 if grasp else 0
            stages[t]=stage
          for t in sample_steps:
            window=[stages[max(0,min(len(states)-1,int(t)+o))] for o in range(-2,3)]
            output[(case,int(t))]=dict(case_id=case,step=int(t),stage=stages[int(t)],stage_window=window,transition=len(set(window))>1)
      finally:runtime.close()
    return [output[(c,int(t))] for c,t in zip(cases,steps)]

if __name__=='__main__':main()
