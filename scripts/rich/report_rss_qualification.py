"""Measured source-controller comparison; no learned-policy inference claim."""
from pathlib import Path
import json
import sys
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from lewam.rich_supervision.rss_study import RUN_ID


def main():
    exp=ROOT/'experiments/rich_supervision';ev=exp/'evidence/modal'/RUN_ID/'qualification-v1'
    rows=json.loads((ev/'records.json').read_text());gate=json.loads((ev/'gate.json').read_text())
    assert gate['passed'] and len(rows)==16
    values={arm:[next(r for r in row['pair'] if r['arm']==arm) for row in rows] for arm in ('reset','progress')}
    fig,axes=plt.subplots(1,3,figsize=(13.5,4.2),layout='constrained')
    fig.suptitle('Controller qualification on 16 paired TRAIN states from eight demonstrations',fontsize=13)
    colors=['#c46a32','#176f9b'];names=['Reset','Preserve progress']
    for ax,metric,title in [(axes[0],'qualified_success','Strict task completions'),(axes[1],'grasp_lost_before_success_within_20','Grasps discarded within 20 actions')]:
        data=[sum(r[metric] for r in values[arm]) for arm in ('reset','progress')]
        ax.bar(names,data,color=colors);ax.set(title=title,ylabel='Cases (out of 16)',ylim=(0,18),yticks=[0,4,8,12,16])
        for i,v in enumerate(data):ax.text(i,v+.3,str(v),ha='center')
    for i,row in enumerate(rows):
        p=[r['steps']-r['takeover_step'] for r in [next(t for t in row['pair'] if t['arm']==arm) for arm in ('reset','progress')]]
        axes[2].plot([0,1],p,color='#b2bdc5',linewidth=1,marker='o',markersize=3)
    means=[np.mean([r['steps']-r['takeover_step'] for r in values[arm]]) for arm in ('reset','progress')]
    axes[2].scatter([0,1],means,color=colors,s=80,zorder=3)
    for i,v in enumerate(means):axes[2].text(i+.04,v,f'{v:.1f}',va='center')
    axes[2].set(xticks=[0,1],xticklabels=names,xlim=(-.2,1.4),ylim=(0,180),title='Paired continuation length',ylabel='Actions after takeover')
    for ax in axes:ax.spines[['top','right']].set_visible(False);ax.tick_params(labelsize=9)
    fig.savefig(exp/'figures/rss_qualification.png',dpi=170);fig.savefig(exp/'figures/rss_qualification.pdf');plt.close(fig)
    (exp/'RSS_QUALIFICATION_REPORT.md').write_text('''# Both controllers finish; only one preserves the existing grasp

**Measured:** both controllers completed all16 fixed TRAIN cases, while the reset
controller discarded an existing grasp in all16 and the progress controller did
so in none. Mean continuation length was124.6 versus48.9 actions. Qualification
passed its unchanged thresholds. This is source-controller performance, before
training any new visual policy.

![Paired controller qualification](figures/rss_qualification.png)

The16 cases comprise two stages from each of eight TRAIN demonstrations, using
recorded human-action prefixes. They are not16 independent demonstrations or
held-out evaluation cases. For both continuations, replay restored the full prefix:
maximum physics-state difference0 and maximum takeover RGB difference0.
Strict completion requires three final native successes, no grasp, at least12 open
actions and hand distance over8cm. The success criterion alone did not distinguish
the two sources' teaching content.

Proceed to240 predeclared prefix attempts across120 TRAIN starts. Actual learned
policy prefixes may differ from these human-derived qualification states. Require
at least30 matched successful correction pairs across20 starts, report all source
failures, and complete the blinded human audit before fitting. No improvement in
learned-policy task success is established yet.

[Exact records](evidence/modal/rss-progress-20261024-v1/qualification-v1/records.json) ·
[Fixed qualification contract](RSS_QUALIFICATION_RUN.md) ·
[Collection contract](RSS_COLLECTION_RUN.md).
Raw traces/videos persist outside Git in Modal Volume `lewam-rich-supervision-storage`.
The exact qualification app is stopped; no TEST or policy fitting occurred.
''')


if __name__=='__main__':main()
