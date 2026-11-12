"""Pre-action paired-benefit probe on frozen FIT halves, using saved features only."""
import json
from pathlib import Path
import numpy as np
from weight_space_repair.checkpoints import sha256_file
from weight_space_repair.observability_probe import fit_predict,metrics
from weight_space_repair.wsp_io import atomic_json


def main():
 here=Path(__file__).resolve().parent;c=json.loads((here/'CONTINUATION_CONTRACT.json').read_text());root=Path(c['output'])
 r=json.loads((root/'completion.json').read_text());assert r['status']=='amended_complete_one_unscored'
 freeze=json.loads((here/'probe_freeze.json').read_text())
 for p,h in freeze['hashes'].items():assert sha256_file(p)==h,p
 results={}
 for source in ['original','rich']:
  records=[]
  for row in r['rows']:
   if row['source']!=source:continue
   o=row['outcomes'];base=o['baseline'];path=Path(row['baseline_directory'])/'features.npz'
   assert sha256_file(path)==base['hashes']['features.npz']
   with np.load(path) as z:
    indices=np.flatnonzero(z['step']<=base['trigger'])
    if not len(indices):raise ValueError('no pre-action feature')
    i=indices[-1]
    records.append(dict(index=row['index'],half=row['half'],label=not base['success'] and o['oracle']['success'],
      outcome='repair' if not base['success'] and o['oracle']['success'] else 'regression' if base['success'] and not o['oracle']['success'] else 'preserved' if base['success'] else 'persistent_failure',
      feature_step=int(z['step'][i]),trigger=base['trigger'],image=z['image'][i].copy(),head=z['head'][i].copy(),clock=np.array([base['trigger']/400.])))
  coverage={half:{str(label):[v['index'] for v in records if v['half']==half and v['label']==label] for label in [False,True]} for half in ['fit','assessment']}
  public=[{k:v[k] for k in ['index','half','label','outcome','feature_step','trigger']} for v in records]
  if any(len(ids)<2 for part in coverage.values() for ids in part.values()):
   results[source]=dict(status='insufficient_benefit_label_coverage',coverage=coverage,records=public);continue
  train=[v for v in records if v['half']=='fit'];test=[v for v in records if v['half']=='assessment'];table={}
  for feature in ['image','head','clock']:
   pred,scale=fit_predict(np.array([v[feature] for v in train]),[v['label'] for v in train],[v['index'] for v in train],np.array([v[feature] for v in test]))
   table[feature]=dict(metrics=metrics([v['label'] for v in test],pred,[v['index'] for v in test]),
     predictions=[dict(index=v['index'],label=v['label'],score=float(s)) for v,s in zip(test,pred)],train_scaling=scale)
  results[source]=dict(status='measured_conditional_benefit_probe',coverage=coverage,records=public,features=table)
 atomic_json(here/'continuation_benefit_probe_results.json',dict(results=results,model_inference_calls=0,simulator_actions=0,policy_weight_edits=0,probe_freeze_sha256=sha256_file(here/'probe_freeze.json')))
 print(json.dumps({s:dict(status=v['status'],coverage=v['coverage'],metrics={k:d['metrics'] for k,d in v.get('features',{}).items()}) for s,v in results.items()},indent=2))

if __name__=='__main__':main()
