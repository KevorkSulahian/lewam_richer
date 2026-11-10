"""Offline audit of fixed native traces. No inference or simulator construction."""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap

LABELS={'A':'Injected bias','B':'LLM edit','C':'Clean / inverse','D':'Matched control'}
COLORS={'A':'#366CA0','B':'#C77732','C':'#666666','D':'#9A739E'}
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def write(p,d):p.write_text(json.dumps(d,indent=2,allow_nan=False)+'\n')
def main(raw,out):
 out.mkdir(exist_ok=False,parents=True)
 done=json.loads((raw/'completion.json').read_text());assert done['status']=='complete'
 for n,h in done['files'].items():assert sha(raw/n)==h
 rows=json.loads((raw/'records.json').read_text());assert len(rows)==8
 plt.rcParams.update({'font.size':11,'axes.spines.top':False,'axes.spines.right':False})
 matrix=np.array([[r['outcomes'][a] for a in LABELS] for r in rows])
 fig,axs=plt.subplots(1,2,figsize=(12,5),gridspec_kw={'width_ratios':[1.1,1]})
 axs[0].imshow(matrix,cmap=ListedColormap(['#ECECEC','#366CA0']),vmin=0,vmax=1,aspect='auto')
 axs[0].set(xticks=range(4),xticklabels=['Injected','LLM','Clean','Control'],yticks=range(8),yticklabels=[f'Start {i}' for i in range(8)],title='All eight independent starts')
 for i in range(8):
  for j in range(4):axs[0].text(j,i,'S' if matrix[i,j] else 'F',ha='center',va='center',color='white' if matrix[i,j] else '#333333')
 axs[1].bar(range(4),matrix.sum(0),color=[COLORS[a] for a in LABELS]);axs[1].set(xticks=range(4),xticklabels=['Injected','LLM','Clean','Control'],ylim=(0,8.8),ylabel='Successful episodes / 8',title='Independent panel; one flow seed per start')
 for j,n in enumerate(matrix.sum(0)):axs[1].text(j,n+.12,f'{n}/8',ha='center')
 fig.suptitle('The practice gain did not replicate: one repair, two regressions',fontsize=14)
 fig.text(.5,.01,'LLM − injected: −12.5 pp; paired bootstrap 95% interval [−50, +25] pp. Small descriptive panel.',ha='center',fontsize=10)
 fig.tight_layout(rect=[0,.05,1,.94]);fig.savefig(out/'outcomes.png',dpi=160);plt.close(fig)
 metrics=[];sources={};selected={2:'Regression',3:'Repair',5:'Regression'}
 for r in rows:
  i=r['initialization'];traces={}
  for a in LABELS:
   p=raw/'evaluations'/f'{i}_0_{a}'/'trace.npz';assert sha(p)==r['details'][a]['trace_sha256'];sources[str(p)]=sha(p)
   with np.load(p) as z:traces[a]={k:z[k] for k in ('actions','rgb','noise','replan_step')}
   assert len(traces[a]['actions'])==r['details'][a]['steps']
  base=traces['A']
  for a,t in traces.items():
   n=min(len(base['noise']),len(t['noise']));assert np.array_equal(base['noise'][:n],t['noise'][:n]);assert np.array_equal(base['rgb'][0],t['rgb'][0])
   nact=min(len(base['actions']),len(t['actions']));diff=np.abs(t['actions'][:nact]-base['actions'][:nact]);at=np.flatnonzero(np.any(diff>1e-6,axis=1))
   metrics.append(dict(start=i,arm=a,label=LABELS[a],success=r['outcomes'][a],steps=len(t['actions']),initial_rgb_equal=True,shared_noise_prefix_equal=True,first_command_difference=int(at[0]) if len(at) else None,x_first_command=float(t['actions'][0,0]),x_mean_abs_difference_on_overlapping_steps=float(diff[:,0].mean()),note='Later actions use diverged observations; overlapping-step difference is descriptive, not fixed-input causal isolation'))
  if i in selected:
   fig,axs=plt.subplots(4,5,figsize=(12,9))
   for row,a in enumerate(LABELS):
    t=traces[a];n=len(t['actions']);steps=[0,min(50,n),min(100,n),min(150,n),n]
    for col,step in enumerate(steps):
     ax=axs[row,col];ax.imshow(t['rgb'][step]);ax.set_xticks([]);ax.set_yticks([]);ax.set_title(f'Action {step}',fontsize=10)
     if col==0:ax.set_ylabel(f'{LABELS[a]}\n'+('Success' if r['outcomes'][a] else 'Failure'),fontsize=10)
   fig.suptitle(f'Start {i}: {selected[i].lower()} under the fixed LLM edit\nSaved RGB at common early action counts and each trajectory endpoint',fontsize=14)
   fig.tight_layout(rect=[0,0,1,.94]);fig.savefig(out/f'start_{i}_frames.png',dpi=140);plt.close(fig)
   fig,axs=plt.subplots(2,1,figsize=(11,6),sharex=True)
   for a,t in traces.items():
    for ax,ch in zip(axs,[0,6]):ax.plot(t['actions'][:,ch],label=LABELS[a],color=COLORS[a],alpha=.85,linewidth=1.2)
   axs[0].set(ylabel='x command [−1,1]',ylim=(-1.1,1.1));axs[1].set(ylabel='Gripper command [−1,1]',ylim=(-1.1,1.1),xlabel='Executed action index',xlim=(0,400));axs[0].legend(ncol=4,fontsize=9)
   fig.suptitle(f'Start {i}: executed commands; lines end when episodes terminate')
   fig.text(.5,.01,'Commands are normalized controller inputs, not displacement. Later differences include feedback from diverged states.',ha='center',fontsize=9)
   fig.tight_layout(rect=[0,.04,1,.94]);fig.savefig(out/f'start_{i}_commands.png',dpi=160);plt.close(fig)
 write(out/'trajectory_metrics.json',metrics);write(out/'source_hashes.json',sources)
 write(out/'verification.json',dict(status='offline_calculation_verified',traces=32,starts=8,hashes_verified=True,initial_rgb_and_noise_prefix_verified=True,api_calls=0,simulator_steps=0,training_updates=0,selection='all8 outcomes; detailed cases are all3 B-vs-A discordances',visual_inspection='pending'))
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('raw',type=Path);p.add_argument('output',type=Path);a=p.parse_args();main(a.raw,a.output)
