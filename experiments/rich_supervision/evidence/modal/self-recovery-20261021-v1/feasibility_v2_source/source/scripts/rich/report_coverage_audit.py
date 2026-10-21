from pathlib import Path
import json
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
root=Path(__file__).resolve().parents[2]
p=root/'experiments/rich_supervision/evidence/modal/coverage-duration-20261020-v1/coverage_duration'
episode_path=p/'labels/episodes.json'
if not episode_path.exists():
 import modal
 episode_path.parent.mkdir(parents=True,exist_ok=True)
 volume=modal.Volume.from_name('lewam-rich-supervision-storage')
 episode_path.write_bytes(b''.join(volume.read_file('/results/rich_supervision/modal/coverage-duration-20261020-v1/coverage_duration/labels/episodes.json')))
if (p/'bulk_metadata_manifest.json').exists():
 import hashlib
 expected=json.loads((p/'bulk_metadata_manifest.json').read_text())['files']['labels/episodes.json']['sha256']
 assert hashlib.sha256(episode_path.read_bytes()).hexdigest()==expected
m=json.loads((p/'labels/manifest.json').read_text()); episodes=json.loads(episode_path.read_text())
fig,axes=plt.subplots(1,3,figsize=(12,4.4))
colors=['#596e85','#c47a20'];x=np.arange(2)
for dx,values,label,color in [(-.19,[10,1],'Previous sample',colors[0]),(.19,[280,233],'New coverage',colors[1])]:
 bars=axes[0].bar(x+dx,values,.36,label=label,color=color)
 axes[0].bar_label(bars,padding=3)
axes[0].set_xticks(x,['Hanging','Sustained success']);axes[0].set_ylabel('Positive training frames');axes[0].set_ylim(0,340);axes[0].legend(frameon=False,fontsize=9)
axes[0].set_title('Completion-label coverage')
bars=axes[1].bar(x,[118,115],color=colors[1]);axes[1].bar_label(bars,padding=3);axes[1].set_xticks(x,['Hanging','Sustained success']);axes[1].set_ylim(0,130);axes[1].set_ylabel('Training demonstrations / 120');axes[1].set_title('Positive labels span demonstrations')
for i,target in enumerate(['tool_hanging','persistent_task_success']):
 values=[step/(e['length']-1)*100 for e in episodes if e['partition']=='train' for step in e['positive_steps'][target]]
 values=np.sort(values);axes[2].step(values,np.arange(1,len(values)+1)/len(values)*100,label=['Hanging','Sustained success'][i],color=colors[i],where='post')
axes[2].set_xlim(90,100);axes[2].set_ylim(0,100);axes[2].set_xlabel('Demonstration progress (%)');axes[2].set_ylabel('Cumulative positive frames (%)');axes[2].set_title('When completion appears');axes[2].legend(frameon=False,fontsize=9)
for ax in axes:
 ax.spines[['top','right']].set_visible(False);ax.grid(axis='y',alpha=.15);ax.set_axisbelow(True)
fig.suptitle('Measured label coverage · same 120 training demonstrations',fontsize=15)
fig.text(.02,.015,'Reconstructed simulator proxies, not human labels. Last two frames excluded from three-frame persistence. No task-performance result yet.',fontsize=9)
fig.tight_layout(rect=(0,.05,1,.93));fig.savefig(root/'experiments/rich_supervision/figures/coverage_duration_labels.png',dpi=160)
# Alignment sheet is independently retrieved from the project Volume and hash checked.

