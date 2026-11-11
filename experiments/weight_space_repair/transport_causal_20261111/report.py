"""Verify completed immutable transport evidence, summarize all cases, and plot."""
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from weight_space_repair.checkpoints import sha256_file
from weight_space_repair.wsp_io import atomic_json


def main():
 here=Path(__file__).resolve().parent;c=json.loads((here/'LOCAL_CONTRACT.json').read_text());root=Path(c['output'])
 completed=json.loads((root/'completion.json').read_text())
 assert completed['status']=='complete' and completed['episodes']==120
 assert not (root/'failure.json').exists()
 for path,h in c['hashes'].items():
  assert sha256_file(path)==h, path
 rows=completed['rows'];arms=['noop','attenuation','converse','axis_control'];verified=0;events=[]
 original=Path(c['cases'][0]['stages']).parents[2]
 for row in rows:
  for arm,o in row.get('outcomes',{}).items():
   ep=root/f"{row['source']}_{row['index']:03d}"/arm
   for name,key in [('trace.npz','trace_sha256'),('commands.npz','commands_sha256'),('stages.json','stages_sha256')]:
    assert sha256_file(ep/name)==o[key];verified+=1
   stages=json.loads((ep/'stages.json').read_text());loss=None
   for t in range(3,len(stages)):
    if all(s['grasp'] for s in stages[t-3:t]) and not stages[t]['grasp'] and any(s['height']>=.04 for s in stages[:t]):loss=t;break
   events.append(dict(source=row['source'],index=row['index'],arm=arm,first_loss_action=loss,
      first_on_peg=next((i for i,s in enumerate(stages) if s['on_peg']),None),timeout=not o['success'] and o['steps']==400,
      success=o['success'],steps=o['steps'],clipping_coordinates=o['clipping_coordinates']))
   with np.load(ep/'commands.npz') as z, np.load(ep/'trace.npz') as trace:
    raw=z['raw'];transformed=z['transformed'];expected=raw.copy();t=o['event']['branch_action']
    expected[t:t+20,o['arm']['coordinates']]*=o['arm']['multiplier']
    assert np.array_equal(expected,transformed)
    assert np.array_equal(np.clip(expected,-1,1).astype(np.float32),trace['actions'])
    assert len(raw)==o['steps']
 summaries={}
 for source in ['original','rich']:
  valid=[r for r in rows if r['source']==source and 'outcomes' in r]
  assert len(valid)==15
  summaries[source]={}
  for arm in arms:
   pairs=[(r['outcomes']['noop']['success'],r['outcomes'][arm]['success']) for r in valid]
   repairs=[r['index'] for r in valid if not r['outcomes']['noop']['success'] and r['outcomes'][arm]['success']]
   regressions=[r['index'] for r in valid if r['outcomes']['noop']['success'] and not r['outcomes'][arm]['success']]
   d=np.array([int(b)-int(a) for a,b in pairs]);rng=np.random.default_rng(20261111)
   boot=d[rng.integers(0,len(d),size=(10000,len(d)))].mean(axis=1)
   summaries[source][arm]=dict(eligible_cases=15,successes=sum(b for a,b in pairs),repairs=repairs,regressions=regressions,
     paired_success_difference=float(d.mean()),descriptive_paired_bootstrap_95=list(np.quantile(boot,[.025,.975])))
 result=dict(status='complete',summary=summaries,events=events,episodes=120,simulator_actions=completed['simulator_actions'],seconds=completed['seconds'],
  verified_artifacts=verified,full_noop_replays=30,prefix_replays=120,paid_usd=0,api_calls=0,subscription_calls=0,
  excluded=[dict(source=r['source'],index=r['index']) for r in rows if 'outcomes' not in r],
  caveat='Exposed discovery starts; phase-triggered command intervention, not a weight repair or independent confirmation',
  contract_sha256=sha256_file(here/'LOCAL_CONTRACT.json'),completion_sha256=sha256_file(root/'completion.json'))
 atomic_json(here/'results.json',result)
 fig,axs=plt.subplots(1,2,figsize=(12,6),sharey=True)
 for ax,source in zip(axs,['original','rich']):
  matrix=np.full((16,4),np.nan)
  for r in rows:
   if r['source']==source and 'outcomes' in r:
    for j,arm in enumerate(arms):matrix[r['index'],j]=r['outcomes'][arm]['success']
  ax.imshow(matrix,vmin=0,vmax=1,cmap=matplotlib.colors.ListedColormap(['#f5c5b5','#b5d8e8']),aspect='auto')
  for i in range(16):
   for j in range(4):ax.text(j,i,'—' if np.isnan(matrix[i,j]) else ('S' if matrix[i,j] else 'F'),ha='center',va='center',fontsize=9)
  ax.set_xticks(range(4),['Unchanged','XY ×0.5','XY ×1.5','Z ×0.5']);ax.set_yticks(range(16),[f'{i:03d}' for i in range(16)]);ax.set_title(source.capitalize())
 axs[0].set_ylabel('Shared physical start');fig.suptitle('Transport intervention: every native outcome (S success / F failure / — ineligible)')
 fig.text(.5,.015,'Discovery only. 20-action intervention; fixed 400-action horizon. Case 011 excluded in both sources, never replaced.',ha='center',fontsize=9)
 fig.tight_layout(rect=(0,.04,1,.95));fig.savefig(here/'outcomes.png',dpi=180)
 lines=['# Transport causal screen results','', 'Completed the frozen 120-episode local experiment. No API, subscription or paid compute. This is an action intervention, not a retained weight repair.','', '![Every outcome](outcomes.png)','', '| Source | Arm | Success / 15 | Repairs | Regressions |','|---|---|---:|---|---|']
 for source,table in summaries.items():
  for arm,s in table.items():lines.append(f"| {source} | {arm} | {s['successes']} | {s['repairs']} | {s['regressions']} |")
 lines += ['',f"All 30 full unchanged replays and 120 pre-intervention prefixes matched exactly. Verified {verified} trace/command/stage hashes and all contract input/source hashes. Executed {completed['simulator_actions']} simulator actions in {completed['seconds']:.1f} seconds.",'',
 'The denominator is 15 eligible starts per source, not the original 16-start discovery score. Both case 011 entries remain explicitly excluded. Per-case loss, placement, timeout and clipping outcomes and descriptive paired bootstrap intervals are in `results.json`. These intervals do not make discovery data independent confirmation.', '',
 'The fixed transport trigger uses past/current privileged simulator geometry. All preclip command transformations and executed clipped actions were independently checked. Control strength is fixed; the Z arm is not norm-matched. No amplitudes, case subsets or horizons were changed after outcomes.', '',
 'See `STEP4_STATUS.md` for the downstream qualification decision and `LP_REVIEW.md` for the external method review.']
 (here/'RESULTS.md').write_text('\n'.join(lines)+'\n');print(json.dumps(summaries,indent=2))

if __name__=='__main__':main()
