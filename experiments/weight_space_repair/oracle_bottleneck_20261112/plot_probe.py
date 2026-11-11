"""Render fixed diagnostic metrics; no fitting or inference."""
import json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
p=Path(__file__).resolve().parent;r=json.loads((p/'results.json').read_text())
f=r['probe']['original']['features'];fig,axs=plt.subplots(1,2,figsize=(9,4))
for ax,key,title in zip(axs,['auc','balanced_accuracy'],['Ranking (AUC)','Fixed threshold (balanced accuracy)']):
 vals=[f[k]['metrics'][key] for k in ['image','head','clock']]
 ax.bar(range(3),vals,color=['#0072B2','#009E73','#888888'],width=.6)
 for i,v in enumerate(vals):ax.text(i,v+.025,f'{v:.3f}',ha='center')
 ax.set_xticks(range(3),['Image','Action head','Clock only']);ax.set_ylim(0,1);ax.axhline(.5,color='black',ls=':',lw=1);ax.set_title(title)
fig.suptitle('Original checkpoint: trigger diagnostic, not repair-benefit prediction')
fig.text(.5,.02,'Assessment: 7 physical starts, only 2 with positive samples. Point estimates; rich coverage insufficient.',ha='center',fontsize=9)
fig.tight_layout(rect=(0,.05,1,.94));fig.savefig(p/'probe.png',dpi=180)
