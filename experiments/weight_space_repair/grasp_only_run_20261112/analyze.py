"""Validate and plot the single frozen new variant against reused references."""
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from weight_space_repair.checkpoints import sha256_file
from weight_space_repair.causal_branch import assert_prefix
from weight_space_repair.wsp_io import atomic_json

h=Path(__file__).resolve().parent;c=json.loads((h/'LOCAL_CONTRACT.json').read_text());root=Path(c['output'])
r=json.loads((root/'completion.json').read_text());terminal=json.loads((root.with_name(root.name+'_preparation')/'worker_terminal.json').read_text())
assert r['status']=='complete_exposed_development' and r['episodes']==6 and r['actions']<=2400 and terminal['exit_code']==0
assert not (root/'failure.json').exists()
for p,d in c['hashes'].items():assert sha256_file(p)==d,p
old=json.loads(Path(c['previous_results']).read_text());base={(x['source'],x['index']):x for x in old['selected_outcomes']}
previous=json.loads(Path(c['prior_guard_results']).read_text());prior={(x['source'],x['index']):x for x in previous['details'] if x['arm']=='combined'}
rows=[];verified=0
for x in r['rows']:
 s,i=x['source'],x['index'];p=root/f'{s}_{i:03d}'/'combined';o=x['outcome']
 for n,d in o['hashes'].items():assert sha256_file(p/n)==d;verified+=1
 with np.load(p/'trace.npz') as z:new={k:z[k] for k in z.files}
 with np.load(Path(base[s,i]['baseline_directory'])/'trace.npz') as z:ref={k:z[k] for k in z.files}
 if o['trigger'] is None:assert all(np.array_equal(new[k],ref[k]) for k in ref)
 else:assert_prefix(ref,new,o['trigger'])
 with np.load(Path(c['prior_guard_output'])/f'{s}_{i:03d}'/'combined'/'trace.npz') as z:before={k:z[k] for k in z.files}
 same=all(np.array_equal(new[k],before[k]) for k in before)
 # Only change is earliest allowed alignment abort. Shared execution must match
 # until the previous run's 28-action abort, or throughout if it never aborted.
 stop_before=prior[s,i]['stop'];cut=None
 if stop_before and stop_before['reason']=='alignment_budget':
  cut=stop_before['step'];assert_prefix(before,new,cut);assert np.array_equal(before['states'][cut],new['states'][cut])
 else:assert same,'Unexpected difference without old alignment abort'
 logs=json.loads((p/'teacher.json').read_text());stop=next((v for v in logs if v.get('stop_reason')),None)
 assert sum(v['phase']!='policy' for v in logs)==o['intervention_actions']<=60
 if stop:
  assert all(v['phase']=='policy' for v in logs[stop['step']:])
  with np.load(p/'raw_commands.npz') as z:np.testing.assert_array_equal(new['actions'][stop['step']:],np.clip(z['raw'][stop['step']:],-1,1).astype(np.float32))
 rows.append(dict(source=s,index=i,baseline_success=base[s,i]['outcomes']['baseline']['success'],previous_combined_success=prior[s,i]['success'],success=o['success'],steps=o['steps'],trigger=o['trigger'],teacher_actions=o['intervention_actions'],stop=None if stop is None else dict(step=stop['step'],reason=stop['stop_reason']),exact_previous_trace=same,exact_until_old_abort=cut))
summary={}
for s in c['cases']:
 group=[x for x in rows if x['source']==s]
 summary[s]=dict(cases=len(group),baseline_successes=sum(x['baseline_success'] for x in group),previous_combined_successes=sum(x['previous_combined_success'] for x in group),successes=sum(x['success'] for x in group),repairs=[x['index'] for x in group if x['success'] and not x['baseline_success']],regressions=[x['index'] for x in group if not x['success'] and x['baseline_success']],noninterventions=[x['index'] for x in group if not x['teacher_actions']])
fig,axes=plt.subplots(1,2,figsize=(10,5))
for ax,s in zip(axes,c['cases']):
 group=[x for x in rows if x['source']==s];matrix=[[int(x[k]) for k in ['baseline_success','previous_combined_success','success']] for x in group]
 ax.imshow(matrix,vmin=0,vmax=1,cmap=matplotlib.colors.ListedColormap(['#f5c5b5','#b5d8e8']),aspect='auto')
 for y,x in enumerate(group):
  for col in range(3):ax.text(col,y,('S' if matrix[y][col] else 'F')+('*' if col>0 and not x['teacher_actions'] else ''),ha='center',va='center')
 ax.set_xticks([0,1,2],['Baseline\nreused','28-action abort\nreused','Grasp-loss only\nnew']);ax.set_yticks(range(len(group)),[f"{x['index']:03d}" for x in group]);ax.set_title(s.capitalize())
fig.suptitle('Six familiar development cases — absolute 60-action teacher cap unchanged')
fig.text(.5,.015,'S success / F failure; * no intervention. Exposed cases, not independent evaluation or weight editing.',ha='center',fontsize=9)
fig.tight_layout(rect=(0,.06,1,.94));fig.savefig(h/'outcomes.png',dpi=170)
atomic_json(h/'results.json',dict(status=r['status'],summary=summary,rows=rows,episodes=r['episodes'],actions=r['actions'],seconds=r['seconds'],verified_artifacts=verified,verified_inputs=len(c['hashes']),completion_sha256=sha256_file(root/'completion.json'),api_calls=0,subscription_calls=0,paid_usd=0,weight_edits=0))
print(json.dumps(summary,indent=2));print(json.dumps(rows,indent=2))
