"""Freeze the user-authorized zero-paid transport screen, before any outcomes."""
import json, shutil
from pathlib import Path
import numpy as np
from weight_space_repair.checkpoints import sha256_file
from weight_space_repair.wsp_io import atomic_json
repo=Path(__file__).resolve().parents[3]; here=Path(__file__).resolve().parent
old=json.loads((here.parent/'three_stage_20261110/LOCAL_CONTRACT.json').read_text())
phase=json.loads((here.parent/'evidence_refresh_20261111/phase_results.json').read_text())
art=repo.parent/'artifacts/research_v2'; rows=[]
original=art/'weight_space_repair_discovery_20261108_v1'
for row in phase['rows']:
 root=original if row['source']=='original' else art/'weight_space_repair_new_rich_discovery_20261108_v1'
 ep=root/'episodes'/f"{row['index']:03d}"; start=original/'starts'/f"{row['index']:03d}"
 verified=json.loads((ep/'verified.json').read_text())
 for name,key in [('trace.npz','trace_sha256'),('stages.npz','stages_sha256')]:
  assert sha256_file(ep/name)==verified[key]
 rows.append(dict(source=row['source'],index=row['index'],event=None if row['anchor'] is None else dict(branch_action=row['anchor']),**{k:str(p) for k,p in dict(case=start/'case.json',state=start/'state.npy',xml=start/'model.xml',trace=ep/'trace.npz',stages=ep/'stages.npz').items()}))
assert len(rows)==32 and sum(r['event'] is not None for r in rows)==30
paths={Path(v) for r in rows for k,v in r.items() if k in ['case','state','xml','trace','stages']}
paths.update(Path(v) for v in old['hashes'] if not '/episodes/' in v and not '/starts/' in v)
paths.update([Path(__file__),here/'run.py',here.parent/'weight_space_repair/transport_causal.py',here.parent/'evidence_refresh_20261111/phase_results.json'])
c={k:old[k] for k in ['stage','paid_cap_usd','llm_calls','retries','checkpoints','config','dataset']}
c.update(status='authorized_local_frozen',authorization='2026-11-11 user: do 3 and 4 then check weight-space-lp; executes proposed local 120 episode scope, zero paid/API',cases=rows,
 arms=dict(noop=dict(coordinates=[0,1],multiplier=1.),attenuation=dict(coordinates=[0,1],multiplier=.5),converse=dict(coordinates=[0,1],multiplier=1.5),axis_control=dict(coordinates=[2],multiplier=.5)),
 maximum_episodes=120,maximum_actions=48000,maximum_seconds=21600,maximum_case_seconds=180,window_actions=20,
 output=str(art/'transport_causal_20261111_v1'),
 compilation_gate='Distinct failure-start repairs recurring with successful-case preservation and control specificity; no discovery fitting. Report all outcomes. No p-value gate.',
 hashes={str(p):sha256_file(p) for p in sorted(paths)})
p=here/'LOCAL_CONTRACT.json'
if p.exists():raise FileExistsError(p)
archive=art/'transport_causal_20261111_v1_preparation';archive.mkdir(exist_ok=False)
for path in paths:
 if path.suffix=='.py':
  target=archive/'source'/path.relative_to(repo);target.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(path,target)
atomic_json(p,c);atomic_json(archive/'contract.json',c)
print(json.dumps(dict(contract=str(p),sha256=sha256_file(p),eligible=30,episodes=120)))
