"""Visualize fixed-probe development subgroup scores without new fitting."""
from pathlib import Path
import json,sys
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
root=Path(__file__).resolve().parents[2]
source=root.parent/'artifacts/research_v2/action_transition_v2'
out=root/'experiments/rich_supervision/research_v2/action_transition_evidence'

def main():
 out.mkdir(exist_ok=True)
 groups=json.loads((source/'results.json').read_text())['groups']
 panels=[('Before and after corrective takeover',[
  ('temporal/prefix','Frozen-policy prefix'),('temporal/onset_0_10','First 11 corrective steps'),('temporal/continuation','Later correction')]),
  ('Post-takeover rows only',[
  ('post/source/shared_success','Shared-success cases'),('post/source/progress_only','Progress-only cases'),
  ('post/physical/transition','Near physical-stage change'),('post/physical/stable','Physically stable')])]
 plt.rcParams.update({'font.size':11,'axes.spines.top':False,'axes.spines.right':False})
 fig,axes=plt.subplots(2,1,figsize=(11,11))
 for ax,(title,items) in zip(axes,panels):
  items=[(k,l) for k,l in items if groups[k]['rows']]
  y=np.arange(len(items));maximum=0
  for j,(model,color,label) in enumerate([('persistence','#aaaaaa','Persistence'),('history','#555555','Previous-only MLP'),('matched','#ba8423','Previous-only residual ridge'),('visual','#2765a5','Previous + visual residual ridge')]):
   values=[groups[k]['mse'][model] for k,_ in items];maximum=max(maximum,max(values))
   bars=ax.barh(y+(j-1.5)*.18,values,height=.16,color=color,label=label)
   for b,v in zip(bars,values):ax.text(v+.003,b.get_y()+b.get_height()/2,f'{v:.3f}',va='center',fontsize=10)
  ax.set_yticks(y,[f"{label}\n{groups[k]['rows']} rows / {groups[k]['episodes']} episodes" for k,label in items])
  ax.invert_yaxis();ax.set_xlim(0,maximum*1.2);ax.set_title(title,loc='left',fontweight='bold');ax.set_xlabel('Episode-mean normalized action MSE · lower is better')
 handles,labels=axes[0].get_legend_handles_labels();fig.legend(handles,labels,loc='upper center',ncol=2,frameon=False)
 fig.text(.02,.015,'Development-selected probes; descriptive subgroups, overlapping episodes. Physical change = a stage change within ±2 steps.',fontsize=10)
 fig.tight_layout(rect=(0,.045,1,.95));fig.savefig(out/'transition_results.png',dpi=180);plt.close(fig)
 print(json.dumps({k:{x:v for x,v in groups[k].items() if x!='episode_values'} for k in ['all','post_takeover']+[k for _,items in panels for k,_ in items]},indent=2))

if __name__=='__main__':main()
