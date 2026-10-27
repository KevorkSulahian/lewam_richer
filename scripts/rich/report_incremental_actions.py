"""Render saved development-only results without fitting or reading audit labels."""
from pathlib import Path
import argparse,json,csv,sys
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from lewam.rich_supervision.provenance import file_sha256
from lewam.rich_supervision.research_probes import paired_interval
from scripts.rich.research_program import write_new

LABELS={'previous_only':'Previous action only','keypoint_maps':'Keypoint maps','keypoint_mean':'Keypoint mean',
 'latent':'Projected latent','preprojector':'Keypoint coordinates','privileged_state':'Privileged state',
 **{f'transformer_{i}':f'Transformer {i}' for i in range(4)},'trunk_grid_2x2':'Trunk 2×2 grid','trunk_mean':'Trunk mean'}

def main():
 p=argparse.ArgumentParser();p.add_argument('--results',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args();a.output.mkdir(parents=True,exist_ok=False)
 data=json.loads(a.results.read_text());rows=data['results']
 best=lambda values:min(values,key=lambda r:r['mse'])
 previous=best([r for r in rows if r['feature']=='previous_only'])
 visual=best([r for r in rows if r['feature'] not in ['previous_only','privileged_state']])
 state=best([r for r in rows if r['feature']=='privileged_state'])
 matched=next(r for r in rows if r['feature']=='previous_only' and r['kind']==visual['kind'] and r['objective']==visual['objective'])
 delta=[previous['per_episode'][e]-v for e,v in visual['per_episode'].items()]
 summary=dict(results_sha256=file_sha256(a.results),best_visual={k:v for k,v in visual.items() if k not in ['per_episode','candidates']},
 best_previous={k:v for k,v in previous.items() if k not in ['per_episode','candidates']},best_privileged={k:v for k,v in state.items() if k not in ['per_episode','candidates']},
 improvement_over_persistence_percent=100*(1-visual['mse']/data['persistence']['mse']),
 improvement_over_best_previous_percent=100*(1-visual['mse']/previous['mse']),
 improvement_over_matched_previous_percent=100*(1-visual['mse']/matched['mse']),
 episodes_better_than_best_previous=int(np.sum(np.asarray(delta)>0)),episodes=len(delta),
 descriptive_best_previous_minus_visual_interval=paired_interval(delta),audit_rows_scored=0)
 write_new(a.output/'summary.json',summary)
 with (a.output/'all_results.csv').open('x',newline='') as f:
  fields=['feature','objective','kind','strength','mse','matched_previous_minus_combined'];w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows({k:r[k] for k in fields} for r in rows)
 plt.rcParams.update({'font.size':11,'axes.spines.top':False,'axes.spines.right':False,'figure.facecolor':'white','axes.titleweight':'bold'})
 fig,ax=plt.subplots(figsize=(10,5.5))
 names=['Repeat previous action','Learned previous action\n(ridge, residual)','Best learned previous action\n(MLP, absolute)','Previous + visual\n(transformer 0, ridge, residual)','Previous + privileged state\n(ridge, residual; diagnostic)']
 values=[data['persistence']['mse'],matched['mse'],previous['mse'],visual['mse'],state['mse']]
 bars=ax.barh(np.arange(5),values,color=['#8a8f98','#6e737c','#434852','#2765a5','#ba8423'],height=.63)
 ax.invert_yaxis();ax.set_yticks(np.arange(5),names);ax.set_xlim(0,max(values)*1.17)
 for bar,v in zip(bars,values):ax.text(v+.002,bar.get_y()+bar.get_height()/2,f'{v:.4f}',va='center')
 ax.set_xlabel('Episode-mean normalized action MSE · lower is better')
 ax.set_title('Visual features add information beyond the previous action',loc='left',pad=18)
 fig.text(.02,.02,'Development only: 444 corrective windows / 24 source episodes. Selected on this same set; no new audit scoring.',fontsize=9,color='#444444')
 fig.tight_layout(rect=(0,.06,1,1));fig.savefig(a.output/'incremental_action_comparison.png',dpi=180);plt.close(fig)
 features=sorted({r['feature'] for r in rows if r['feature']!='previous_only'},key=lambda k:best([r for r in rows if r['feature']==k and r['kind']=='ridge'])['mse'])
 fig,ax=plt.subplots(figsize=(10,7))
 for i,(objective,color,marker) in enumerate([('absolute','#ba8423','s'),('residual','#2765a5','o')]):
  vals=[next(r['mse'] for r in rows if r['feature']==k and r['kind']=='ridge' and r['objective']==objective) for k in features]
  ax.scatter(vals,np.arange(len(features))+(i-.5)*.18,c=color,marker=marker,s=50,label=objective.title()+' action target')
 ax.axvline(data['persistence']['mse'],c='#555555',linestyle='--',linewidth=1,label='Persistence')
 ax.set_yticks(np.arange(len(features)),[LABELS[k]+(' (diagnostic)' if k=='privileged_state' else '') for k in features]);ax.invert_yaxis();ax.set_xlim(left=0)
 ax.set_xlabel('Episode-mean normalized action MSE · lower is better');ax.legend(loc='upper right',fontsize=9)
 ax.set_title('Previous action + each representation: ridge probes',loc='left',pad=16)
 ax.grid(axis='x',alpha=.18);fig.text(.02,.015,'Development only, 24 episodes. Same action-error scale; residual predicts a change and adds the previous action back.',fontsize=9)
 fig.tight_layout(rect=(0,.05,1,1));fig.savefig(a.output/'incremental_action_layers.png',dpi=180);plt.close(fig)
 print(json.dumps(summary,indent=2))

if __name__=='__main__':main()
