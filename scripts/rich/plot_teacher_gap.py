"""Source-backed offline diagnostic figure."""
import json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
ROOT=Path(__file__).resolve().parents[2];BASE=ROOT/'experiments/rich_supervision/research_v2'
r=json.loads((BASE/'teacher_gap_results/summary.json').read_text())
fig,axes=plt.subplots(1,2,figsize=(12,5.2),layout='constrained')
arms=['short','long','physical','memory','both','persistence']
labels=['Two-frame keypoints','Long observable history','Long + physical state','Long + teacher memory','Long + both','Previous-action persistence']
values=[r['scores'][a] for a in arms]
axes[0].barh(range(6),values,color=['#8aa7b2','#39748e','#8aa7b2','#c08443','#8aa7b2','#4e845e'])
axes[0].set_yticks(range(6),labels);axes[0].invert_yaxis();axes[0].set_xlim(0,2.6)
axes[0].set_xlabel('Episode-mean standardized action MSE (lower is better)')
for i,v in enumerate(values):axes[0].text(v+.03,i,f'{v:.4f}',va='center')
axes[0].set_title('Nine evaluation episodes; all teacher records retained')
names=['memory_vs_observable','both_vs_physical','both_vs_memory']
labels=['Memory vs observable','Memory beyond physical','Physical beyond memory']
for i,name in enumerate(names):
 v=r['comparisons'][name];d=v['absolute_reduction'];lo,hi=v['interval']
 axes[1].errorbar(d,i,xerr=[[d-lo],[hi-d]],fmt='o',color='#39748e',capsize=4)
axes[1].set_yticks(range(3),labels);axes[1].invert_yaxis();axes[1].axvline(0,color='gray',linestyle='--')
axes[1].set_xlabel('Absolute MSE reduction (right favors added information)')
axes[1].set_title('Paired 95% episode bootstrap intervals')
fig.suptitle('Offline readout diagnostic — no policy training or task-success claim',fontsize=13)
fig.supxlabel('No privileged block passed the fixed screen. Persistence has the lowest point error.\nAlready explored FIT records; one source encoder; linear readouts; wide uncertainty.',fontsize=10)
fig.savefig(BASE/'teacher_gap_results/overview.png',dpi=160)
