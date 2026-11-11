"""Freeze sources and local authorization; never launch or repeat native work."""
import json,shutil
from pathlib import Path
from weight_space_repair.checkpoints import sha256_file
from weight_space_repair.wsp_io import atomic_json
here=Path(__file__).resolve().parent;repo=here.parents[2];art=repo.parent/'artifacts/research_v2'
old=json.loads((here.parent/'oracle_bottleneck_20261112/LOCAL_CONTRACT.json').read_text())
excluded=[]
for p in sorted(art.rglob('case.json')):
 if 'source' in p.parts or 'site-packages' in p.parts:continue
 try:r=json.loads(p.read_text())
 except (ValueError,UnicodeError):continue
 if 'state_sha256' in r and 'environment_seed' in r:excluded.append(str(p))
assert excluded
sources=set(Path(v) for v in old['hashes'] if v.endswith('.py'))
sources.update([here/'run.py',here/'prepare.py',here/'PLAN.md',here.parent/'weight_space_repair/placement_oracle.py',here.parent/'weight_space_repair/oracle_screen.py',repo/'lewam/rich_supervision/square_corrections.py',here.parent/'weight_space_repair/enriched_oracle.py'])
paths=sources|set(map(Path,excluded))|{Path(old['dataset']),Path(old['config']),*map(Path,old['checkpoints'].values())}
seeds=[dict(environment_seed=811112100+i,flow_seed=911112100+i) for i in range(64)]
used={json.loads(Path(p).read_text())['environment_seed'] for p in excluded};assert not used&{s['environment_seed'] for s in seeds}
c=dict(status='authorized_local_frozen',authorization='2026-11-12 user: do it; new bounded FIT baseline pool, failure/control selection and unchanged oracle; zero paid/API',
 cases=seeds,checkpoints=old['checkpoints'],config=old['config'],dataset=old['dataset'],excluded_cases=excluded,
 maximum_episodes=224,maximum_actions=89600,maximum_seconds=28800,maximum_case_seconds=180,paid_cap_usd=0,api_calls=0,retries=0,
 partition='FIT',probe_fit_indices=list(range(32)),probe_assessment_indices=list(range(32,64)),
 qualification=dict(minimum_distinct_repairs=2,maximum_regressions=0,minimum_repairs_not_shared_by_release_control=1),
 output=str(art/'enriched_oracle_20261112_v1'),hashes={str(p):sha256_file(p) for p in sorted(paths)})
p=here/'LOCAL_CONTRACT.json'
if p.exists():raise FileExistsError(p)
archive=art/'enriched_oracle_20261112_v1_preparation';archive.mkdir(exist_ok=False)
for source in sources:
 target=archive/'source'/source.relative_to(repo);target.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(source,target)
atomic_json(p,c);atomic_json(archive/'contract.json',c)
print(json.dumps(dict(contract_sha256=sha256_file(p),excluded_case_files=len(excluded),output=c['output'])))
