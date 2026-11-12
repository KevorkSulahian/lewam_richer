"""Read-only retrospective audit. No model imports, inference, or simulator calls."""
import hashlib,json
from pathlib import Path
from collections import Counter
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

HERE=Path(__file__).resolve().parent
SOURCE=HERE.parent/'continuation_results.json'
ROOT=Path('/home/hero/lewam_richer/artifacts/research_v2/enriched_oracle_20261112_v2')
OUT=ROOT.parent/'enriched_oracle_trace_audit_20261112'
COLORS={'baseline':'#29658c','oracle':'#b35b28','release_only':'#646464'}
STYLES={'baseline':'-','oracle':'--','release_only':':'}

def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def first(values,start=0):
 return next((i for i in range(start,len(values)) if values[i]),None)

def main():
 OUT.mkdir(exist_ok=True)
 result=json.loads(SOURCE.read_text());records=[];manifest={str(SOURCE):sha(SOURCE)}
 fig,axes=plt.subplots(6,3,figsize=(15,18),sharex=True)
 for ri,row in enumerate(result['selected_outcomes']):
  source,index=row['source'],row['index'];t=row['outcomes']['baseline']['trigger'];name=f'{source}_{index:03d}'
  record={'case':name,'role':row['role'],'trigger':t,'remaining_action_slots':400-t,'arms':{}}
  sheet,sa=plt.subplots(3,5,figsize=(12,8))
  for ai,arm in enumerate(COLORS):
   p=Path(row['baseline_directory']) if arm=='baseline' else ROOT/name/arm
   o=row['outcomes'][arm]
   for file,h in o['hashes'].items():assert sha(p/file)==h;manifest[str(p/file)]=h
   stages=json.loads((p/'stages.json').read_text());teacher=json.loads((p/'teacher.json').read_text())
   with np.load(p/'trace.npz') as z:actions=z['actions'].copy();rgb=z['rgb'].copy()
   assert len(stages)==len(teacher)==len(actions)==o['steps'] and len(rgb)==len(actions)+1
   distance=np.array([s['peg_xy'] for s in stages]);height=np.array([s['height'] for s in stages]);grasp=np.array([s['grasp'] for s in stages]);peg=np.array([s['on_peg'] for s in stages])
   phases=Counter(x['phase'] for x in teacher)
   events={phase:first([x['phase']==phase for x in teacher],t) for phase in ['align_lower','release','retreat','policy']}
   # Stages[i] is state AFTER zero-based action i. rgb[k] is state after k actions.
   loss=first(~grasp,t);on=first(peg,t)
   sampled={str(k):stages[min(k,len(stages))-1] for k in [t,min(t+15,len(stages)),min(t+30,len(stages)),min(t+60,len(stages)),len(stages)]}
   window=stages[t-20:t]
   pre={'height_net_mm':1000*(window[-1]['height']-window[0]['height']),'peg_xy_net_mm':1000*(window[-1]['peg_xy']-window[0]['peg_xy']),'peg_xy_range_mm':1000*np.ptp([v['peg_xy'] for v in window])}
   record['arms'][arm]={'pre_trigger_20_samples':pre,'teacher_gripper_command_values':np.unique(actions[[x['phase']!='policy' for x in teacher],-1]).tolist(),'success':o['success'],'steps':o['steps'],'phases':dict(phases),'phase_first_action_index':events,'first_post_trigger_grasp_false_after_actions':None if loss is None else loss+1,'first_post_trigger_on_peg_after_actions':None if on is None else on+1,'at_trigger':stages[t-1],'post_trigger_min_peg_xy_m':float(distance[t:].min()),'final':stages[-1],'snapshots_after_actions':sampled,'intervention_actions':o['intervention_actions']}
   x=np.arange(1,len(stages)+1)-t
   for ci,(y,label) in enumerate([(distance*1000,'Peg XY distance (mm)'),(height*1000,'Height above initial (mm)'),(grasp.astype(int),'Grasp indicator')]):
    ax=axes[ri,ci];ax.plot(x,y,color=COLORS[arm],ls=STYLES[arm],label=arm,linewidth=1.5)
    ax.axvline(0,color='black',lw=.7);ax.axvline(60,color='black',lw=.7,ls=':');ax.grid(alpha=.18);ax.set_ylabel(label);ax.set_title(f'{name} / {row["role"]}' if ci==0 else '')
    ax.set_xlim(-25,290)
   for col,k in enumerate([t,min(t+15,len(actions)),min(t+30,len(actions)),min(t+60,len(actions)),len(actions)]):
    sa[ai,col].imshow(rgb[k]);sa[ai,col].set_xticks([]);sa[ai,col].set_yticks([]);sa[ai,col].set_title(f'{k} actions'+(' / final' if col==4 else ''),fontsize=9)
    if col==0:sa[ai,col].set_ylabel(arm+'\n'+('success' if o['success'] else 'failure'))
  for ci in [0,1]:
   axes[ri,ci].set_ylim((0,80) if ci==0 else (-80,120))
  axes[ri,2].set_ylim(-.1,1.1);axes[ri,2].set_yticks([0,1])
  sheet.suptitle(f'{name}: saved frames; trigger before action {t}; final frames have different times')
  sheet.tight_layout(rect=(0,0,1,.95));sheet.savefig(OUT/f'{name}_frames.png',dpi=130);plt.close(sheet)
  records.append(record)
 for ax in axes[-1]:ax.set_xlabel('Actions relative to trigger (0); dotted line: 60-action teacher limit')
 axes[0,1].legend(loc='upper right',fontsize=9)
 fig.suptitle('Saved trajectories: intervention timing, placement distance, height and grasp\nPost-action samples; fixed axes across cases; lines end at success or horizon',fontsize=15)
 fig.tight_layout(rect=(0,0,1,.965));fig.savefig(HERE/'trajectories.png',dpi=160);plt.close(fig)
 output={'analysis':'retrospective_selected_cases_no_new_run','source_result_sha256':sha(SOURCE),'input_hashes':manifest,'cases':records,'model_inference_calls':0,'simulator_actions':0,'api_calls':0,'paid_usd':0,'frames_directory':str(OUT),'time_convention':'action index zero-based; stages[i] post action i; rgb[k] after k actions; phase starts are action indices'}
 (HERE/'results.json').write_text(json.dumps(output,indent=2)+'\n')
 for r in records:
  print(r['case'],'trigger',r['trigger'])
  for a,v in r['arms'].items():print(a,'phases',v['phases'],'phase_start',v['phase_first_action_index'],'grasp_loss',v['first_post_trigger_grasp_false_after_actions'],'onpeg',v['first_post_trigger_on_peg_after_actions'],'final',v['final'])

if __name__=='__main__':main()
