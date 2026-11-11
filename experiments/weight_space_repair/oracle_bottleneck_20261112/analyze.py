"""Readback, frozen causal gate and fixed baseline-only observability diagnostic."""
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from weight_space_repair.checkpoints import sha256_file
from weight_space_repair.wsp_io import atomic_json
from weight_space_repair.causal_branch import assert_prefix
from weight_space_repair.observability_probe import fit_predict,metrics


def main():
 here=Path(__file__).resolve().parent;c=json.loads((here/'LOCAL_CONTRACT.json').read_text());root=Path(c['output'])
 r=json.loads((root/'completion.json').read_text());assert r['status']=='complete' and r['episodes']==128 and r['actions']<=51200
 assert not (root/'failure.json').exists()
 for p,h in c['hashes'].items():assert sha256_file(p)==h,p
 split=json.loads((root/'split_lock.json').read_text());assert split['all_starts_frozen_before_inference']
 assert len({s['state_sha256'] for s in split['records']})==16
 verified=0;full_replays=0;prefixes=0;tables={};probes={};details=[]
 for row in r['rows']:
  base=root/f"{row['source']}_{row['index']:03d}"/'baseline'
  with np.load(base/'trace.npz') as z:reference={k:z[k] for k in z.files}
  for arm,o in row['outcomes'].items():
   p=root/f"{row['source']}_{row['index']:03d}"/arm
   for name,h in o['hashes'].items():assert sha256_file(p/name)==h;verified+=1
   assert len(json.loads((p/'stages.json').read_text()))==o['steps']
   if arm!='baseline':
    with np.load(p/'trace.npz') as z:
     trace={k:z[k] for k in z.files}
     if arm=='replay' or o['trigger'] is None:
      assert all(np.array_equal(trace[k],reference[k]) for k in reference);full_replays+=1
     else:assert_prefix(reference,trace,o['trigger']);prefixes+=1
    if arm=='replay':
     with np.load(base/'features.npz') as a,np.load(p/'features.npz') as b:
      assert all(np.array_equal(a[k],b[k]) for k in a.files)
  details.append(dict(source=row['source'],index=row['index'],**{arm:{k:o[k] for k in ['success','steps','trigger','intervention_actions']} for arm,o in row['outcomes'].items()}))
 for source in ['original','rich']:
  rows=[v for v in r['rows'] if v['source']==source];table={}
  for arm in ['baseline','replay','oracle','release_only']:
   table[arm]=dict(successes=sum(v['outcomes'][arm]['success'] for v in rows),
    repairs=[v['index'] for v in rows if not v['outcomes']['baseline']['success'] and v['outcomes'][arm]['success']],
    regressions=[v['index'] for v in rows if v['outcomes']['baseline']['success'] and not v['outcomes'][arm]['success']])
  specific=set(table['oracle']['repairs'])-set(table['release_only']['repairs']);q=c['qualification']
  table['gate']=dict(qualified=len(table['oracle']['repairs'])>=q['minimum_distinct_repairs'] and len(table['oracle']['regressions'])<=q['maximum_regressions'] and len(specific)>=q['minimum_repairs_not_shared_by_release_control'],oracle_specific_repairs=sorted(specific),requirements=q)
  tables[source]=table
  banks=[]
  for row in rows:
   with np.load(root/f"{source}_{row['index']:03d}"/'baseline/features.npz') as z:
    take=z['near']
    banks.append(dict(index=row['index'],y=z['eligible'][take],head=z['head'][take],image=z['image'][take],clock=z['step'][take,None]/400.,step=z['step'][take]))
  coverage={}
  for name,ids in [('fit',range(8)),('probe',range(8,16))]:
   coverage[name]={str(label):[b['index'] for b in banks if b['index'] in ids and np.any(b['y']==label)] for label in [False,True]}
  if any(len(ids)<2 for d in coverage.values() for ids in d.values()):
   probes[source]=dict(status='insufficient_physical_start_class_coverage',coverage=coverage);continue
  train=[b for b in banks if b['index']<8];test=[b for b in banks if b['index']>=8]
  y=np.concatenate([b['y'] for b in train]);yt=np.concatenate([b['y'] for b in test]);g=np.concatenate([np.full(len(b['y']),b['index']) for b in train]);gt=np.concatenate([np.full(len(b['y']),b['index']) for b in test])
  scores={}
  for feature in ['image','head','clock']:
   score,scaling=fit_predict(np.concatenate([b[feature] for b in train]),y,g,np.concatenate([b[feature] for b in test]))
   scores[feature]=dict(metrics=metrics(yt,score,gt),predictions=[dict(index=int(i),label=bool(v),score=float(s)) for i,v,s in zip(gt,yt,score)],train_scaling=scaling)
  probes[source]=dict(status='measured_trigger_diagnostic_not_repair_probe',coverage=coverage,features=scores)
 final=dict(status='complete',episodes=128,actions=r['actions'],seconds=r['seconds'],summary=tables,probe=probes,details=details,
   verified_artifacts=verified,full_replays=full_replays,intervention_prefixes=prefixes,baseline_feature_replays=32,
   real_candidates=0,independent_evaluation_episodes=0,api_calls=0,subscription_calls=0,paid_usd=0,
   completion_sha256=sha256_file(root/'completion.json'),contract_sha256=sha256_file(here/'LOCAL_CONTRACT.json'))
 atomic_json(here/'results.json',final)
 fig,axs=plt.subplots(1,2,figsize=(10,6),sharey=True)
 arms=['baseline','oracle','release_only']
 for ax,source in zip(axs,['original','rich']):
  matrix=np.array([[int(row[arm]['success']) for arm in arms] for row in details if row['source']==source])
  ax.imshow(matrix,vmin=0,vmax=1,cmap=matplotlib.colors.ListedColormap(['#f5c5b5','#b5d8e8']),aspect='auto')
  for i in range(16):
   row=next(d for d in details if d['source']==source and d['index']==i)
   for j,arm in enumerate(arms):ax.text(j,i,('S' if matrix[i,j] else 'F')+('*' if row[arm]['trigger'] is not None else ''),ha='center',va='center')
  ax.set_xticks(range(3),['Baseline','Placement oracle','Release-only']);ax.set_yticks(range(16),[f'{i:03d}' for i in range(16)]);ax.set_title(source.capitalize())
 axs[0].set_ylabel('Fresh FIT physical start');fig.suptitle('Placement oracle: S success / F failure; * trigger reached')
 fig.text(.5,.015,'All 16 starts retained. Same physical starts across sources. Privileged action intervention; no weight edit.',ha='center',fontsize=9)
 fig.tight_layout(rect=(0,.04,1,.95));fig.savefig(here/'outcomes.png',dpi=180)
 print(json.dumps(dict(summary=tables,probe={k:dict(status=v['status'],coverage=v['coverage'],metrics={f:w['metrics'] for f,w in v.get('features',{}).items()}) for k,v in probes.items()},verified=verified),indent=2))

if __name__=='__main__':main()
