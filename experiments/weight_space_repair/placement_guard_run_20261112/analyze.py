"""Read-only validation and visualization of the complete engineering comparison."""
import json
from pathlib import Path
from collections import Counter
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from weight_space_repair.checkpoints import sha256_file
from weight_space_repair.causal_branch import assert_prefix
from weight_space_repair.wsp_io import atomic_json

here=Path(__file__).resolve().parent
c=json.loads((here/'LOCAL_CONTRACT.json').read_text());root=Path(c['output'])
r=json.loads((root/'completion.json').read_text());terminal=json.loads((root.with_name(root.name+'_preparation')/'worker_terminal.json').read_text())
assert r['status']=='complete_exposed_development' and r['episodes']==28 and r['actions']<=11200 and terminal['exit_code']==0
assert not (root/'failure.json').exists()
for p,h in c['hashes'].items():assert sha256_file(p)==h,p
old=json.loads(Path(c['previous_results']).read_text());base={(x['source'],x['index']):x for x in old['selected_outcomes']}
lookup={(x['source'],x['index'],x['arm']):x for x in r['rows']}
assert len(lookup)==28
verified=0;details=[]
for row in r['rows']:
 s,i,a=row['source'],row['index'],row['arm'];p=root/f'{s}_{i:03d}'/a;o=row['outcome'];b=base[s,i]
 for n,h in o['hashes'].items():assert sha256_file(p/n)==h;verified+=1
 with np.load(Path(b['baseline_directory'])/'trace.npz') as z:reference={k:z[k] for k in z.files}
 with np.load(p/'trace.npz') as z:trace={k:z[k] for k in z.files}
 if a=='replay' or o['trigger'] is None:assert all(np.array_equal(reference[k],trace[k]) for k in reference)
 else:assert_prefix(reference,trace,o['trigger'])
 if a=='legacy':
  with np.load(Path(c['previous_output'])/f'{s}_{i:03d}'/'oracle'/'trace.npz') as z:assert all(np.array_equal(z[k],trace[k]) for k in z.files)
 log=json.loads((p/'teacher.json').read_text());stages=json.loads((p/'stages.json').read_text());assert len(log)==len(stages)==o['steps']
 assert sum(x['phase']!='policy' for x in log)==o['intervention_actions']
 stop=next((x for x in log if x.get('stop_reason')),None)
 if stop:
  assert all(x['phase']=='policy' for x in log[stop['step']:])
  with np.load(p/'raw_commands.npz') as z:np.testing.assert_array_equal(trace['actions'][stop['step']:],np.clip(z['raw'][stop['step']:],-1,1).astype(np.float32))
 details.append(dict(source=s,index=i,arm=a,success=o['success'],steps=o['steps'],trigger=o['trigger'],teacher_actions=o['intervention_actions'],phase_counts=dict(Counter(x['phase'] for x in log)),stop=None if stop is None else dict(step=stop['step'],reason=stop['stop_reason']),first_on_peg=next((j+1 for j,x in enumerate(stages) if x['on_peg']),None)))
summary={}
for s,ids in c['cases'].items():
 table={}
 for a in c['arms']:
  rows=[x for x in details if x['source']==s and x['arm']==a]
  table[a]=dict(cases=len(rows),successes=sum(x['success'] for x in rows),repairs=[x['index'] for x in rows if x['success'] and not base[s,x['index']]['outcomes']['baseline']['success']],regressions=[x['index'] for x in rows if not x['success'] and base[s,x['index']]['outcomes']['baseline']['success']],noninterventions=[x['index'] for x in rows if x['teacher_actions']==0])
 summary[s]=table
fig,axes=plt.subplots(1,2,figsize=(12,5),gridspec_kw={'width_ratios':[1,1]})
cols=['baseline','oracle','trigger_only','teacher_only','combined','release_new'];labels=['Baseline\nreused','Old oracle\nreused','Trigger\nonly','Teacher\nonly','Both','Release at\nnew trigger']
for ax,(s,ids) in zip(axes,c['cases'].items()):
 matrix=[];marks=[]
 for i in ids:
  row=[];mark=[]
  for a in cols:
   o=base[s,i]['outcomes'][a] if a in ['baseline','oracle'] else lookup[s,i,a]['outcome']
   row.append(int(o['success']));mark.append(('S' if o['success'] else 'F')+('*' if a not in ['baseline','oracle'] and o['intervention_actions']==0 else ''))
  matrix.append(row);marks.append(mark)
 ax.imshow(matrix,vmin=0,vmax=1,cmap=matplotlib.colors.ListedColormap(['#f5c5b5','#b5d8e8']),aspect='auto')
 for y in range(len(ids)):
  for x in range(len(cols)):ax.text(x,y,marks[y][x],ha='center',va='center')
 ax.set_xticks(range(len(cols)),labels,fontsize=8);ax.set_yticks(range(len(ids)),[f'{i:03d}' for i in ids]);ax.set_title(s.capitalize())
fig.suptitle('Exposed-case development comparison — all six selected starts')
fig.text(.5,.015,'S success / F failure; * no teacher actions. Historical columns reused. No independent-generalization claim.',ha='center',fontsize=9)
fig.tight_layout(rect=(0,.06,1,.93));fig.savefig(here/'outcomes.png',dpi=170)
result=dict(status=r['status'],summary=summary,details=details,episodes=r['episodes'],actions=r['actions'],seconds=r['seconds'],verified_new_artifacts=verified,api_calls=0,subscription_calls=0,paid_usd=0,weight_edits=0,independent_evaluation_episodes=0,completion_sha256=sha256_file(root/'completion.json'))
atomic_json(here/'results.json',result);print(json.dumps(summary,indent=2))
