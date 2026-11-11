"""Saved-data stage separation, not causal identification; no simulator calls."""
import json
from collections import Counter
from pathlib import Path
import numpy as np
from weight_space_repair.checkpoints import sha256_file
from weight_space_repair.wsp_io import atomic_json
here=Path(__file__).resolve().parent;prior=here.parent/'transport_causal_20261111'
c=json.loads((prior/'LOCAL_CONTRACT.json').read_text());result=json.loads((prior/'results.json').read_text());root=Path(c['output'])

def classify(samples, success):
 if success:return 'success'
 if any(s['on_peg'] for s in samples):return 'on_peg_without_completion'
 loss=[t for t in range(3,len(samples)) if all(s['grasp'] for s in samples[t-3:t]) and not samples[t]['grasp'] and any(s['height']>=.04 for s in samples[:t])]
 if any(samples[t]['peg_xy']>.06 for t in loss):return 'transport_grasp_loss'
 if any(s['grasp'] and s['height']>=.04 and s['peg_xy']<=.03 for s in samples):return 'held_near_peg_unfinished'
 if any(s['height']>=.04 for s in samples):return 'raised_other_unfinished'
 return 'no_raised_grasp'

rows=[];hashes={}
for item in c['cases']:
 p=Path(item['stages']);assert sha256_file(p)==c['hashes'][str(p)];hashes[str(p)]=sha256_file(p)
 with np.load(p) as z:
  f,h,g=z['flags'],z['height'],z['geometry']
  samples=[dict(grasp=bool(a[0]),on_peg=bool(a[1]),height=float(b),peg_xy=float(np.linalg.norm(d[:2]))) for a,b,d in zip(f,h,g)]
 rows.append(dict(source=item['source'],index=item['index'],arm='saved_source',category=classify(samples,bool(f[:,3].any()))))
for row in json.loads((root/'completion.json').read_text())['rows']:
 for arm,o in row.get('outcomes',{}).items():
  p=root/f"{row['source']}_{row['index']:03d}"/arm/'stages.json';assert sha256_file(p)==o['stages_sha256'];hashes[str(p)]=sha256_file(p)
  rows.append(dict(source=row['source'],index=row['index'],arm=arm,category=classify(json.loads(p.read_text()),o['success'])))
groups={f'{source}/{arm}':dict(Counter(r['category'] for r in rows if r['source']==source and r['arm']==arm)) for source in ['original','rich'] for arm in ['saved_source','noop','attenuation','converse','axis_control']}
atomic_json(here/'separation.json',dict(rows=rows,groups=groups,input_hashes=hashes,trajectories=152,distinct_physical_starts=16,
 definition='Exclusive descriptive hierarchy: native success; any on-peg; raised grasp loss >6cm from peg; held raised <=3cm from peg; other raised; no raised grasp. Thresholds ours, exploratory.',
 warning='Repeated interventions are not independent starts; categories do not identify cause.',api_calls=0,simulator_actions=0))
print(json.dumps(groups,indent=2))
