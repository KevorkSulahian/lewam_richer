"""Re-render saved descriptive results; no inference or simulator calls."""
import json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
p=Path(__file__).resolve().parent
a=json.loads((p/'results.json').read_text()); b=json.loads((p/'phase_results.json').read_text())
fig,axs=plt.subplots(1,2,figsize=(11,4),sharey=True)
for ax,data,phase in zip(axs,[a,b],[False,True]):
    for j,(source,success) in enumerate([('original',False),('original',True),('rich',False),('rich',True)]):
        vals=[]
        for r in data['rows']:
            if r['source']!=source or r['success']!=success:continue
            m=r['metrics'] if phase else (r['event'] if r.get('event') else None)
            if m: vals.append(m['hand_xy_speed_cm_s' if phase else 'hand_xy_speed_pre_cm_s'])
        ax.scatter([j+(i-(len(vals)-1)/2)*.035 for i in range(len(vals))],vals,marker='o' if success else 'x',color='#0072B2' if success else '#D55E00')
    ax.set_xticks(range(4),['Original\nfail (5)','Original\nsuccess (10)','Rich\nfail (4)','Rich\nsuccess (11)'])
    ax.set_title('Before first grasp loss' if not phase else 'At common transport-stage anchor')
    ax.set_ylim(bottom=0);ax.grid(axis='y',alpha=.2)
axs[0].set_ylabel('Mean hand XY speed in preceding 10 actions (cm/s)')
fig.suptitle('Comparing different stages exaggerates the speed contrast',fontsize=13)
fig.text(.5,.01,'Saved discovery data; 16 shared starts / 32 trajectories. Case 011 has no eligible event in either source. Descriptive only.',ha='center',fontsize=8)
fig.tight_layout(rect=(0,.05,1,.95));fig.savefig(p/'speed_comparison.png',dpi=180)
