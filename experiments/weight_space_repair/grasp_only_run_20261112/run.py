"""Single-use local exposed-case engineering comparison; never resume/retry."""
import json,time,os,sys
from pathlib import Path
import numpy as np
import torch,h5py
from weight_space_repair.native import configure
from weight_space_repair.checkpoints import load_state_dict,sha256_file
from weight_space_repair.wsp_io import atomic_json
from weight_space_repair.grasp_only_screen import episode
from lewam.models.lewam import build_model
from lewam.rich_supervision.square_runtime import SquareRuntime


def run(path):
 c=json.loads(Path(path).read_text())
 if not (c['execution_enabled'] and c['maximum_episodes']==6 and c['maximum_actions']==2400 and c['maximum_seconds']==1800 and c['paid_cap_usd']==0 and c['retries']==0):raise ValueError('scope mismatch')
 for p,h in c['hashes'].items():
  if sha256_file(p)!=h:raise ValueError(f'hash differs {p}')
 root=Path(c['output']);root.mkdir(exist_ok=False)
 atomic_json(root/'intent.json',dict(contract=c,contract_sha256=sha256_file(path)))
 start=time.monotonic();rows=[];episodes=0;actions=0;runtime=None
 previous=json.loads(Path(c['previous_results']).read_text());lookup={(r['source'],r['index']):r for r in previous['selected_outcomes']}
 cases=json.loads(Path(c['starts_root'],'split_lock.json').read_text())['records']
 with h5py.File(c['dataset']) as h:metadata=json.loads(h['data'].attrs['env_args'])
 cfg=json.loads(Path(c['config']).read_text())
 def execute(source,index,arm,model):
  nonlocal runtime,episodes,actions
  left=1800-(time.monotonic()-start)
  if left<=0 or episodes>=6 or actions>=2400:raise TimeoutError('run cap')
  case=cases[index];p=Path(c['starts_root'])/'starts'/f'{index:03d}'
  row=lookup[source,index]
  with np.load(Path(row['baseline_directory'])/'trace.npz') as z:reference={k:z[k] for k in z.files}
  runtime=SquareRuntime(metadata,seed=case['environment_seed'])
  out=episode(model,cfg,runtime,(p/'model.xml').read_text(),np.load(p/'state.npy'),case,root/f'{source}_{index:03d}'/arm,arm,reference,maximum_seconds=min(180,left))
  runtime.close();runtime=None;episodes+=1;actions+=out['steps']
  record=dict(source=source,index=index,arm=arm,outcome=out);rows.append(record)
  atomic_json(root/'rows.json',rows);atomic_json(root/'progress.json',dict(episodes=episodes,actions=actions,seconds=time.monotonic()-start,**record))
  expected=c['expected_triggers'][f'{source}_{index:03d}']['new' if arm in ['trigger_only','combined','release_new'] else 'old']
  if out['trigger']!=expected:raise ValueError('first trigger differs from frozen baseline scan')
  print(json.dumps(dict(episodes=episodes,source=source,index=index,arm=arm,success=out['success'],trigger=out['trigger'],intervention_actions=out['intervention_actions'])),flush=True)
  return out
 try:
  for source,checkpoint in c['checkpoints'].items():
   state=load_state_dict(checkpoint);model=build_model(cfg).cuda().eval().requires_grad_(False);model.load_state_dict(state,strict=True)
   for index in c['cases'][source]:execute(source,index,'combined',model)
   assert all(torch.equal(v.cpu(),state[k]) for k,v in model.state_dict().items()),'weights changed'
   del model
  assert episodes==6
  result=dict(status='complete_exposed_development',episodes=episodes,actions=actions,seconds=time.monotonic()-start,rows=rows,api_calls=0,subscription_calls=0,paid_usd=0,weight_edits=0)
  atomic_json(root/'completion.json',result);return result
 except BaseException as exc:
  atomic_json(root/'failure.json',dict(status='incomplete_no_retry',error=f'{type(exc).__name__}: {exc}',episodes=episodes,actions=actions));raise
 finally:
  if runtime is not None:runtime.close()

if __name__=='__main__':
 started=time.monotonic()
 try:
  configure();r=run(sys.argv[1]);atomic_json(Path(sys.argv[2]),dict(status=r['status'],exit_code=0,pid=os.getpid(),seconds=time.monotonic()-started))
 except BaseException as exc:
  atomic_json(Path(sys.argv[2]),dict(status='stopped_no_retry',exit_code=1,pid=os.getpid(),error=f'{type(exc).__name__}: {exc}'));raise
