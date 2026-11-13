"""Freeze only the local H stage; never launch paid or native policy work."""
import json,hashlib,shutil
from pathlib import Path
from weight_space_repair.research_partitions import registry,validate_registry

here=Path(__file__).resolve().parent;repo=here.parents[2];art=repo.parent/'artifacts/research_v2'
old=json.loads((repo/'experiments/weight_space_repair/grasp_only_run_20261112/LOCAL_CONTRACT.json').read_text())
candidate=repo/'experiments/weight_space_repair/grasp_only_run_20261112/CANDIDATE.json'
excluded=[]
for p in sorted(art.rglob('case.json')):
 try:r=json.loads(p.read_text())
 except (ValueError,OSError):continue
 if 'state_sha256' in r and 'environment_seed' in r:excluded.append(p)
records=registry();validate_registry(records,[json.loads(p.read_text())['environment_seed'] for p in excluded])
registry_path=here/'PARTITIONS.json'
with registry_path.open('x') as f:json.dump(dict(status='seed_reservations_frozen_before_H',records=records,execution_does_not_generate_C_D_V_T=True),f,indent=2)
out=art/'helper_assessment_20261113_v1';prep=out.with_name(out.name+'_preparation');prep.mkdir(exist_ok=False)
paths={Path(p) for p in old['hashes'] if p.endswith('.py')}|{Path(old['dataset']),Path(old['config']),*map(Path,old['checkpoints'].values()),candidate,here/'run_helper.py',here/'prepare_helper.py',here/'STAGE_H_PLAN.md',registry_path,repo/'experiments/weight_space_repair/weight_space_repair/research_partitions.py'}|set(excluded)
def sha(p):
 d=hashlib.sha256()
 with p.open('rb') as f:
  for b in iter(lambda:f.read(8*1024*1024),b''):d.update(b)
 return d.hexdigest()
for p,d in json.loads(candidate.read_text())['source_hashes'].items():assert sha(Path(p))==d,p
c=dict(status='authorized_local_helper_assessment',execution_enabled=True,authorization='User run it all; frozen zero-paid stageH with dependent collection gates',registry=str(registry_path),checkpoints=old['checkpoints'],dataset=old['dataset'],config=old['config'],output=str(out),excluded_cases=list(map(str,excluded)),maximum_episodes=384,maximum_actions=153600,maximum_seconds=28800,paid_cap_usd=0,api_calls=0,retries=0,hashes={str(p):sha(p) for p in sorted(paths)})
with (here/'H_CONTRACT.json').open('x') as f:json.dump(c,f,indent=2)
shutil.copy2(here/'H_CONTRACT.json',prep/'contract.json')
for p in paths:
 if p.suffix=='.py' and p.is_relative_to(repo):
  dest=prep/'source'/p.relative_to(repo);dest.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(p,dest)
print(json.dumps(dict(excluded_case_files=len(excluded),frozen_inputs=len(paths),registry_records=len(records),output=str(out))))
