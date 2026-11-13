"""New fixed H cohort; full three-arm local assessment, no retries."""
import json,time,sys,os
from pathlib import Path
import numpy as np
import torch,h5py
from lewam.models.lewam import build_model
from lewam.rich_supervision.square_runtime import SquareRuntime
from weight_space_repair.native import configure,prepare_start,digest
from weight_space_repair.checkpoints import sha256_file,load_state_dict
from weight_space_repair.wsp_io import atomic_json
from weight_space_repair.placement_guard_comparison import episode as reference_episode
from weight_space_repair.grasp_only_screen import episode as candidate_episode
from weight_space_repair.placement_safeguards import trigger_evidence
from weight_space_repair.research_partitions import validate_registry,helper_gate


def run(path):
 c=json.loads(Path(path).read_text());root=Path(c['output'])
 if not(c['execution_enabled'] and c['maximum_episodes']==384 and c['maximum_actions']==153600 and c['paid_cap_usd']==0 and c['retries']==0):raise ValueError('scope mismatch')
 for p,h in c['hashes'].items():
  if sha256_file(p)!=h:raise ValueError(f'hash differs: {p}')
 planned=json.loads(Path(c['registry']).read_text())['records'];old=[json.loads(Path(p).read_text()) for p in c['excluded_cases']]
 validate_registry(planned,[r['environment_seed'] for r in old])
 root.mkdir(exist_ok=False);atomic_json(root/'intent.json',dict(contract=c,contract_sha256=sha256_file(path)))
 started=time.monotonic();episodes=0;actions=0;rows=[];runtime=None
 def remaining():
  left=c['maximum_seconds']-(time.monotonic()-started)
  if left<=0 or episodes>=384 or actions>=153600:raise TimeoutError('scope cap; no retry')
  return min(180,left)
 try:
  with h5py.File(c['dataset']) as h:
   metadata=json.loads(h['data'].attrs['env_args']);excluded={digest(np.asarray(d['states'][0],dtype=np.float64)) for d in h['data'].values()}
  excluded|={r['state_sha256'] for r in old};cases=[]
  for r in planned:
   if r['partition']!='H':continue
   remaining();i=r['index'];case=prepare_start(metadata,r['environment_seed'],r['flow_seed'],400,root/'starts'/f'{i:03d}')
   if case['state_sha256'] in excluded:raise ValueError('duplicate exposed state; no replacement')
   excluded.add(case['state_sha256']);cases.append(dict(**case,index=i,partition='H'))
   atomic_json(root/'preparation_progress.json',dict(locked_starts=len(cases),policy_episodes=0))
  atomic_json(root/'split_lock.json',dict(records=cases,all_locked_before_policy_inference=True,registry_sha256=sha256_file(c['registry']),fit_eligible=False))
  cfg=json.loads(Path(c['config']).read_text())
  for source,checkpoint in c['checkpoints'].items():
   state_dict=load_state_dict(checkpoint);model=build_model(cfg).cuda().eval().requires_grad_(False);model.load_state_dict(state_dict,strict=True)
   for case in cases:
    i=case['index'];start=root/'starts'/f'{i:03d}';runtime=SquareRuntime(metadata,seed=case['environment_seed']);outcomes={};reference=None;expected=None
    for arm in ['baseline','candidate','release']:
     p=root/f'{source}_{i:03d}'/arm
     fn=candidate_episode if arm=='candidate' else reference_episode
     internal='combined' if arm=='candidate' else 'release_new' if arm=='release' else 'baseline'
     result=fn(model,cfg,runtime,(start/'model.xml').read_text(),np.load(start/'state.npy'),case,p,internal,reference,maximum_seconds=remaining())
     outcomes[arm]=result;episodes+=1;actions+=result['steps']
     atomic_json(root/'progress.json',dict(source=source,index=i,arm=arm,success=result['success'],trigger=result['trigger'],episodes=episodes,actions=actions,seconds=time.monotonic()-started))
     print(json.dumps(dict(source=source,index=i,arm=arm,success=result['success'],trigger=result['trigger'],episodes=episodes)),flush=True)
     if arm=='baseline':
      with np.load(p/'trace.npz') as z:reference={k:z[k] for k in z.files}
      stages=json.loads((p/'stages.json').read_text());expected=next((t for t in range(len(stages)) if trigger_evidence(stages[:t],remaining_actions=400-t)['eligible']),None)
     elif result['trigger']!=expected:raise ValueError('branch trigger differs from baseline history')
    runtime.close();runtime=None;rows.append(dict(source=source,index=i,partition='H',outcomes=outcomes));atomic_json(root/'rows.json',rows)
   assert all(torch.equal(v.cpu(),state_dict[k]) for k,v in model.state_dict().items()),'weights changed'
   del model
  assert episodes==384 and len(rows)==128
  gates={s:helper_gate([r for r in rows if r['source']==s]) for s in c['checkpoints']}
  result=dict(status='complete_helper_assessment',rows=rows,gates=gates,episodes=episodes,actions=actions,seconds=time.monotonic()-started,api_calls=0,paid_usd=0)
  atomic_json(root/'completion.json',result);return result
 except BaseException as exc:
  atomic_json(root/'failure.json',dict(status='incomplete_no_retry',error=f'{type(exc).__name__}: {exc}',episodes=episodes,actions=actions));raise
 finally:
  if runtime is not None:runtime.close()

if __name__=='__main__':
 try:
  configure();r=run(sys.argv[1]);atomic_json(Path(sys.argv[2]),dict(status=r['status'],exit_code=0,pid=os.getpid()))
 except BaseException as exc:
  atomic_json(Path(sys.argv[2]),dict(status='stopped_no_retry',exit_code=1,pid=os.getpid(),error=f'{type(exc).__name__}: {exc}'));raise
