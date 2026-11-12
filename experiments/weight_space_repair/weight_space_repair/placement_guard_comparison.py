"""Prospective guard comparison adapter; archived oracle_screen stays unchanged.

Versioned native comparison adapter. No automatic fitting; guard run contract required.
"""
import json,time
from pathlib import Path
import numpy as np
import torch
from .checkpoints import load_state_dict,sha256_file
from .native import CapturePolicy,policy_env,pixels_info,digest,prepare_start
from .wsp_io import atomic_json
from .placement_oracle import sample,ready,PlacementOracle
from .placement_safeguards import GuardedPlacementOracle, trigger_evidence
from .causal_branch import assert_prefix


def episode(model,cfg,runtime,xml,state,case,output,arm,reference=None,*,maximum_seconds=180):
 if arm not in ['baseline','replay','legacy','trigger_only','teacher_only','combined','release_only','release_new']:raise ValueError('unknown comparison arm')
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
    trigger_detail=trigger_evidence(stages,remaining_actions=case['horizon']-step)
    eligible=trigger_detail['eligible'] if arm in ['trigger_only','combined','release_new'] else ready(stages)
    if trigger is None and eligible:
     trigger=step
     if reference is not None:
      assert_prefix(reference,arrays(),step)
      if not np.array_equal(runtime.state(),reference['states'][step]):raise ValueError('branch state differs')
     if arm in ['release_only','release_new']:teacher=PlacementOracle(task,release_only=True)
     elif arm not in ['baseline','replay']:teacher=GuardedPlacementOracle(task,safeguards=arm in ['teacher_only','combined'])
    old=len(policy.replans);raw=policy.get_action(pixels_info(policy,image))[0];raws.append(raw.copy())
    if len(policy.replans)>old:
     z=policy.replans[-1]['z'][0]
     # Current encoded observation at end of causal history; no future pixels.
     image_feature=z[..., -1, :].reshape(-1)
     latest=stages[-1] if stages else dict(grasp=False,height=0.,peg_xy=1.,on_peg=False)
     features.append(dict(step=step,head=head['feature'].copy(),image=image_feature.copy(),eligible=eligible,
                          near=bool(latest['grasp'] and latest['height']>=.04 and latest['peg_xy']<=.03 and not latest['on_peg'])))
    command=np.clip(raw,-1,1).astype(np.float32);entry=dict(step=step,phase='policy',trigger_evidence=trigger_detail)
    if teacher is not None and (isinstance(teacher,GuardedPlacementOracle) or step-trigger<60):
     if isinstance(teacher,GuardedPlacementOracle):command,detail=teacher.action(task,command)
     else:command,detail=teacher.action(task)
     entry.update(detail)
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

