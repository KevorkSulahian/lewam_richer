"""Single-use local FIT oracle screen and baseline feature capture."""
import json,time
from pathlib import Path
import numpy as np
import torch
from .checkpoints import load_state_dict,sha256_file
from .native import CapturePolicy,policy_env,pixels_info,digest,prepare_start
from .wsp_io import atomic_json
from .placement_oracle import sample,ready,PlacementOracle
from .causal_branch import assert_prefix


def episode(model,cfg,runtime,xml,state,case,output,arm,reference=None,*,maximum_seconds=180):
 output=Path(output);output.mkdir(parents=True,exist_ok=False)
 atomic_json(output/'intent.json',dict(case=case,arm=arm))
 policy=CapturePolicy(model,cfg,frameskip=5,action_dim=7,num_exec_actions=2,flow_seed=case['flow_seed']);policy_env(policy)
 states=[];actions=[];images=[];stages=[];features=[];teacher_log=[];raws=[];head={};flow_count=0
 trigger=None;teacher=None;success=False;started=time.monotonic()
 def hook(_module,inputs,output_tensor):
  nonlocal flow_count
  flow_count+=1
  if flow_count%model.n_flow_steps==0:
   head['feature']=inputs[0].detach().cpu().numpy()[0,:2].mean(axis=0)
 def arrays():
  out=dict(states=np.asarray(states),actions=np.asarray(actions),rgb=np.asarray(images),final_state=runtime.state())
  if policy.replans:
   out.update({k:np.concatenate([r[k] for r in policy.replans]) for k in ['z','pad','noise','chunk']})
   out['replan_step']=np.array([r['step'] for r in policy.replans])
  return out
 handle=model.action_out[1].register_forward_hook(hook)
 try:
  image=runtime.reset(xml,state,seed=case['environment_seed']);images.append(image)
  if digest(runtime.state())!=case['state_sha256'] or digest(image)!=case['rgb_sha256']:raise ValueError('initial state/RGB mismatch')
  task=runtime.env.env;initial_z=float(task.sim.data.body_xpos[task.obj_body_id[task.nuts[task.nut_id].name]][2])
  with torch.inference_mode():
   for step in range(case['horizon']):
    if time.monotonic()-started>maximum_seconds:raise TimeoutError('episode time cap; no retry')
    eligible=ready(stages)
    if trigger is None and eligible:
     trigger=step
     if reference is not None:
      assert_prefix(reference,arrays(),step)
      if not np.array_equal(runtime.state(),reference['states'][step]):raise ValueError('branch state differs')
     if arm in ['oracle','release_only']:teacher=PlacementOracle(task,release_only=arm=='release_only')
    old=len(policy.replans);raw=policy.get_action(pixels_info(policy,image))[0];raws.append(raw.copy())
    if len(policy.replans)>old:
     z=policy.replans[-1]['z'][0]
     # Current encoded observation at end of causal history; no future pixels.
     image_feature=z[..., -1, :].reshape(-1)
     latest=stages[-1] if stages else dict(grasp=False,height=0.,peg_xy=1.,on_peg=False)
     features.append(dict(step=step,head=head['feature'].copy(),image=image_feature.copy(),eligible=eligible,
                          near=bool(latest['grasp'] and latest['height']>=.04 and latest['peg_xy']<=.03 and not latest['on_peg'])))
    command=np.clip(raw,-1,1).astype(np.float32);entry=dict(step=step,phase='policy')
    if teacher is not None and step-trigger<60:
     command,detail=teacher.action(task);entry.update(detail)
    states.append(runtime.state());actions.append(command);teacher_log.append(entry)
    image,success=runtime.step(command);images.append(image);stages.append(sample(task,initial_z))
    if success:break
  trace=arrays()
  if reference is not None:
   if arm=='replay' or trigger is None:
    equality={k:np.array_equal(trace[k],reference[k]) for k in reference}
    if not all(equality.values()):raise ValueError(f'full replay mismatch: {equality}')
   else:assert_prefix(reference,trace,trigger)
  np.savez_compressed(output/'trace.npz',**trace)
  np.savez_compressed(output/'features.npz',step=np.array([r['step'] for r in features]),head=np.array([r['head'] for r in features]),image=np.array([r['image'] for r in features]),eligible=np.array([r['eligible'] for r in features]),near=np.array([r['near'] for r in features]))
  np.savez_compressed(output/'raw_commands.npz',raw=np.asarray(raws))
  atomic_json(output/'stages.json',stages);atomic_json(output/'teacher.json',teacher_log)
  result=dict(success=bool(success),steps=len(actions),trigger=trigger,intervention_actions=sum(r['phase']!='policy' for r in teacher_log),
   seconds=time.monotonic()-started,full_replay_exact=bool(reference is not None and (arm=='replay' or trigger is None)),prefix_exact=reference is not None,
   hashes={name:sha256_file(output/name) for name in ['trace.npz','features.npz','raw_commands.npz','stages.json','teacher.json']})
  atomic_json(output/'outcome.json',result);return result
 except BaseException as exc:
  np.savez_compressed(output/'partial_trace.npz',**arrays());atomic_json(output/'failure.json',dict(error=f'{type(exc).__name__}: {exc}',steps=len(actions)));raise
 finally:handle.remove()


def run(contract_path):
 from lewam.models.lewam import build_model
 from lewam.rich_supervision.square_runtime import SquareRuntime
 import h5py
 c=json.loads(Path(contract_path).read_text())
 if (c['status']!='authorized_local_frozen' or c['paid_cap_usd']!=0 or c['api_calls']!=0 or c['retries']!=0
     or len(c['cases'])!=16 or c['maximum_episodes']!=128 or c['maximum_actions']!=51200 or c['maximum_seconds']>21600):raise ValueError('scope mismatch')
 for p,h in c['hashes'].items():
  if sha256_file(p)!=h:raise ValueError(f'hash differs: {p}')
 root=Path(c['output']);root.mkdir(exist_ok=False,parents=True);atomic_json(root/'intent.json',dict(contract=c,contract_sha256=sha256_file(contract_path)))
 started=time.monotonic();runtime=None;rows=[]
 def remaining():
  left=c['maximum_seconds']-(time.monotonic()-started)
  if left<=0:raise TimeoutError('total cap; no retry')
  return min(180,left)
 try:
  with h5py.File(c['dataset']) as h:
   metadata=json.loads(h['data'].attrs['env_args'])
   excluded={digest(np.asarray(d['states'][0],dtype=np.float64)) for d in h['data'].values()}
  for p in c['excluded_cases']:
   case=json.loads(Path(p).read_text());excluded.add(case['state_sha256'])
  cases=[]
  for i,seeds in enumerate(c['cases']):
   remaining();case=prepare_start(metadata,seeds['environment_seed'],seeds['flow_seed'],400,root/'starts'/f'{i:03d}')
   if case['state_sha256'] in excluded:raise ValueError('duplicate/exposed initialization; no replacement')
   excluded.add(case['state_sha256']);cases.append(dict(index=i,partition='FIT',probe_split='fit' if i<8 else 'probe',**case))
  atomic_json(root/'split_lock.json',dict(records=cases,all_starts_frozen_before_inference=True,TEST=[],validation=[],source_pretraining_exposure='Original provenance not guaranteed unseen; retrained rich uses historical FIT data. New factory starts excluded from known starts and demonstration initial states.'))
  cfg=json.loads(Path(c['config']).read_text())
  for source,checkpoint in c['checkpoints'].items():
   state_dict=load_state_dict(checkpoint);model=build_model(cfg).cuda().eval().requires_grad_(False);model.load_state_dict(state_dict,strict=True)
   for case in cases:
    i=case['index'];start=root/'starts'/f'{i:03d}';state=np.load(start/'state.npy');xml=(start/'model.xml').read_text()
    runtime=SquareRuntime(metadata,seed=case['environment_seed']);outcomes={};ref=None
    for arm in ['baseline','replay','oracle','release_only']:
     path=root/f'{source}_{i:03d}'/arm
     outcomes[arm]=episode(model,cfg,runtime,xml,state,case,path,arm,ref,maximum_seconds=remaining())
     if arm=='baseline':
      with np.load(path/'trace.npz') as z:ref={k:z[k] for k in z.files}
     if ref is not None and arm in ['oracle','release_only'] and outcomes[arm]['trigger']!=outcomes['baseline']['trigger']:
      raise ValueError('trigger differs before intervention')
     atomic_json(root/'progress.json',dict(source=source,index=i,arm=arm,completed_groups=len(rows),seconds=time.monotonic()-started))
     print(json.dumps(dict(source=source,index=i,arm=arm,**{k:outcomes[arm][k] for k in ['success','steps','trigger']})),flush=True)
    runtime.close();runtime=None;rows.append(dict(source=source,index=i,outcomes=outcomes));atomic_json(root/'rows.json',rows)
   if any(not torch.equal(v.cpu(),state_dict[k]) for k,v in model.state_dict().items()):raise ValueError('weights changed')
   del model
  result=dict(status='complete',rows=rows,episodes=sum(len(r['outcomes']) for r in rows),actions=sum(o['steps'] for r in rows for o in r['outcomes'].values()),seconds=time.monotonic()-started,api_calls=0,paid_usd=0)
  atomic_json(root/'completion.json',result);return result
 except BaseException as exc:
  atomic_json(root/'failure.json',dict(status='incomplete_no_retry',error=f'{type(exc).__name__}: {exc}'));raise
 finally:
  if runtime is not None:runtime.close()
