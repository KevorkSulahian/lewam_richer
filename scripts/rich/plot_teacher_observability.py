"""Static source-backed audit figure, without new inference or simulation."""
import json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
ROOT=Path(__file__).resolve().parents[2];BASE=ROOT/'experiments/rich_supervision/research_v2'
s=json.loads((BASE/'teacher_observability_results/summary.json').read_text());d=json.loads((BASE/'teacher_observability_results/exact_history_collisions.json').read_text())
fig,axes=plt.subplots(1,2,figsize=(11,4.8),layout='constrained')
labels=list(s['phase_counts']);values=list(s['phase_counts'].values())
axes[0].barh(labels[::-1],values[::-1],color='#39748e');axes[0].set_xlabel('Recorded teacher actions');axes[0].set_title('Teacher phase before action: all 5,208 pairs')
for i,v in enumerate(values[::-1]):axes[0].text(v+15,i,str(v),va='center')
axes[0].set_xlim(0,max(values)*1.18)
labels=['Identical image\nhistories','Different commands\n(raw difference >1e-6)','Larger differences\n(action MSE ≥0.01)']
values=[d['duplicate_groups'],d['varying_command_groups'],d['groups_mse_at_least_001']]
axes[1].bar(range(3),values,color=['#94a9b0','#507e90','#c08443']);axes[1].set_xticks(range(3),labels,fontsize=9);axes[1].set_ylim(0,95);axes[1].set_ylabel('Groups (nested subsets)');axes[1].set_title('Exact two-frame cropped histories')
for i,v in enumerate(values):axes[1].text(i,v+2,str(v),ha='center')
fig.suptitle('Saved FIT paired collection — failed collection, no policy training',fontsize=12)
fig.supxlabel('All 16 larger-difference groups also differ in teacher phase and simulator state.\nThis is target ambiguity in saved data, not a causal explanation or task-success result.',fontsize=9)
fig.savefig(BASE/'teacher_observability_results/overview.png',dpi=160)
