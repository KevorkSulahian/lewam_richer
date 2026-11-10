import json
from pathlib import Path
from weight_space_repair.wsp_io import atomic_json
from weight_space_repair.checkpoints import sha256_file
h=Path(__file__).resolve().parent;c=json.loads((h/'DIAGNOSIS_CONTRACT.json').read_text())
parent=Path(c['output']);budget=json.loads((parent/'api_budget/budget.json').read_text())
assert (parent/'failure.json').exists() and budget['calls']==2 and not budget['failed']
root=parent.with_name('three_stage_diagnosis_20261110_v2_preparation');root.mkdir(mode=0o700)
remaining=[]
for s in c['sessions']:
 if (parent/s['id']).exists():continue
 prompt=root/(s['id']+'.txt')
 prompt.write_text(Path(s['prompt']).read_text()+'''\nKERNEL API CLARIFICATION (same for every audit in this condition).
Do not access private or dunder attributes (including __doc__), globals or vars.
load(name) and load_original(name) return cloned tensors. save_edit(name,tensor)
records a bounded replacement tensor. drop_edit(name) removes that replacement.
edited() lists edited names. read_result(name) loads a permitted saved forward
array by its returned filename; kernel_info() reports the sandbox status.
A rejected code cell consumes one cell and returns an error without execution;
no failed inference or API request is retried. Imports allowed: torch,numpy,math.
''')
 remaining.append({**s,'prompt':str(prompt)})
c.update(status='authorized_continuation',sessions=remaining,
 output=str(parent.with_name('three_stage_diagnosis_20261110_v2')),
 previous_output=str(parent),previous_budget_sha256=sha256_file(parent/'api_budget/budget.json'),
 proposed_paid_cap_usd=100-budget['conservative_charged_usd'],maximum_calls=36,
 maximum_native_episodes=24,maximum_snapshots=48,maximum_seconds=7200,
 continuation_reason='Only three untouched audits; first stopped audit excluded; explicit kernel admission feedback, same sandbox')
c['hashes']={p:v for p,v in c['hashes'].items() if p!=str(h/'diagnosis.py')}
c['hashes'][str(h/'diagnosis_v2.py')]=sha256_file(h/'diagnosis_v2.py')
for s in remaining:c['hashes'][s['prompt']]=sha256_file(s['prompt'])
p=h/'DIAGNOSIS_CONTINUATION_CONTRACT.json';assert not p.exists();atomic_json(p,c)
atomic_json(h/'diagnosis_continuation_authorization.json',dict(status='authorized_frozen',
 contract_sha256=sha256_file(p),paid_cap_usd=c['proposed_paid_cap_usd'],
 user_authorization='Existing 2026-11-10 user do it approves four audits up to $100; only three unstarted audits continue, no repeat of network_000',
 previous_conservative_charge_usd=budget['conservative_charged_usd'],aggregate_cap_usd=100))
print('Prepared only',[s['id'] for s in remaining],'remaining ceiling',c['proposed_paid_cap_usd'])
