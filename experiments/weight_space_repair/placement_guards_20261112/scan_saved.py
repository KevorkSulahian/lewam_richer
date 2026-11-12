"""Counterfactual eligibility only; no intervention outcomes or model calls."""
import json,hashlib
from pathlib import Path
from weight_space_repair.placement_safeguards import trigger_evidence,GuardConfig
from weight_space_repair.placement_oracle import ready

here=Path(__file__).resolve().parent
setup=json.loads((here/'SETUP.json').read_text())
for p,h in setup['hashes'].items():assert hashlib.sha256(Path(p).read_bytes()).hexdigest()==h
source=Path('/home/hero/lewam_richer/artifacts/research_v2/enriched_oracle_20261112_v2/completion.json')
r=json.loads(source.read_text());rows=[]
for row in r['baseline_rows']:
 p=Path(row['baseline_directory'])/'stages.json'
 assert hashlib.sha256(p.read_bytes()).hexdigest()==row['baseline']['hashes']['stages.json']
 stages=json.loads(p.read_text());old=[];new=[]
 for t in range(len(stages)):
  if ready(stages[:t]):old.append(t)
  if trigger_evidence(stages[:t],remaining_actions=400-t,config=GuardConfig(**setup['config']))['eligible']:new.append(t)
 assert (old[0] if old else None)==row['baseline']['trigger']
 rows.append(dict(source=row['source'],index=row['index'],baseline_success=row['baseline']['success'],legacy_first=old[0] if old else None,new_first=new[0] if new else None,stages_sha256=row['baseline']['hashes']['stages.json']))
summary={}
for source_name in ['original','rich']:
 group=[x for x in rows if x['source']==source_name]
 summary[source_name]={arm:{str(success):[x['index'] for x in group if x['baseline_success']==success and x[arm] is not None] for success in [False,True]} for arm in ['legacy_first','new_first']}
output=dict(status='retrospective_eligibility_only',source_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),setup_sha256=hashlib.sha256((here/'SETUP.json').read_bytes()).hexdigest(),rows=rows,summary=summary,model_calls=0,simulator_actions=0,repair_outcomes_measured=False)
(here/'saved_scan.json').write_text(json.dumps(output,indent=2)+'\n')
print(json.dumps(summary,indent=2))
