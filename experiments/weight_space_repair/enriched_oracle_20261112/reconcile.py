"""Read-only reconciliation after vanished worker; never retry an intent."""
import json
from pathlib import Path
from weight_space_repair.checkpoints import sha256_file
from weight_space_repair.wsp_io import atomic_json
here=Path(__file__).resolve().parent;c=json.loads((here/'LOCAL_CONTRACT.json').read_text());root=Path(c['output'])
rows=json.loads((root/'baseline_rows.json').read_text());verified=0
for p,h in c['hashes'].items():assert sha256_file(p)==h,p
for row in rows:
 p=root/f"{row['source']}_{row['index']:03d}"/'baseline'
 assert json.loads((p/'outcome.json').read_text())==row['baseline']
 for name,h in row['baseline']['hashes'].items():assert sha256_file(p/name)==h;verified+=1
complete={(r['source'],r['index']) for r in rows};unknown=[];untouched=[]
for source in ['original','rich']:
 for i in range(64):
  p=root/f'{source}_{i:03d}'/'baseline'
  if (source,i) in complete:continue
  if p.exists():
   assert (p/'intent.json').exists() and not (p/'outcome.json').exists()
   unknown.append(dict(source=source,index=i,intent=str(p/'intent.json'),intent_sha256=sha256_file(p/'intent.json'),partial_trace_exists=(p/'partial_trace.npz').exists()))
  else:untouched.append(dict(source=source,index=i))
assert not (root/'selection.json').exists() and not list(root.glob('*/oracle')) and not list(root.glob('*/release_only'))
assert len(rows)==34 and unknown and len(unknown)==1 and unknown[0]['source']=='original' and unknown[0]['index']==34
assert len(untouched)==93
result=dict(status='interrupted_incomplete_no_retry',worker_observed_absent=True,terminal_receipt_present=(root/'completion.json').exists() or (root/'failure.json').exists(),
 known_completed_episodes=len(rows),known_actions=sum(r['baseline']['steps'] for r in rows),unknown_episodes=unknown,
 unknown_action_budget_debit=400,untouched=untouched,verified_artifacts=verified,source_input_hashes_verified=True,
 completed_baselines=[dict(source=r['source'],index=r['index'],success=r['baseline']['success'],trigger=r['baseline']['trigger']) for r in rows],
 baseline_rows_sha256=sha256_file(root/'baseline_rows.json'),split_lock_sha256=sha256_file(root/'split_lock.json'),
 contract_sha256=sha256_file(here/'LOCAL_CONTRACT.json'),progress=json.loads((root/'progress.json').read_text()),
 oracle_episodes=0,api_calls=0,subscription_calls=0,paid_usd=0,automatic_resubmission=False,
 cause='Unknown; process and exec session absent, no native terminal receipt. Do not infer crash cause or unknown outcome.')
atomic_json(here/'reconciliation.json',result)
print(json.dumps({k:v for k,v in result.items() if k not in ['untouched','completed_baselines']},indent=2))
