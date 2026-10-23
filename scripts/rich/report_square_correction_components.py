"""Plot all native objective components from saved completed histories."""
from pathlib import Path
import argparse,json
import numpy as np

def main():
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    p=argparse.ArgumentParser();p.add_argument('--evidence',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    histories={arm:json.loads((a.evidence/'fits'/arm/'history.json').read_text()) for arm in ('control','corrective')}
    assert all(len(h)==20 and [r['pass_number'] for r in h]==list(range(1,21)) for h in histories.values())
    fig,axes=plt.subplots(2,3,figsize=(13,7),facecolor='#f8fafc',sharex=True)
    for arm,color in [('control','#2563eb'),('corrective','#0d9488')]:
        history=histories[arm]
        for row,partition in enumerate(['training','validation']):
            for column,(metric,label) in enumerate([('act','Action flow objective'),('state','World prediction objective'),('reg','Latent regularization objective')]):
                values=[r[partition][metric] for r in history];assert np.isfinite(values).all()
                ax=axes[row,column];ax.plot(range(1,21),values,label=arm,color=color,lw=2);ax.set_title(label)
                ax.set_ylabel('Training mixture' if partition=='training' else 'Ordinary validation');ax.spines[['top','right']].set_visible(False)
                if row==1:ax.set_xlabel('Additional complete ordinary-data passes')
    axes[0,0].legend(frameon=False);fig.suptitle('Native objective components · lower loss optimizes the training objectives',fontsize=14,fontweight='bold')
    fig.text(.5,.015,'Training mixtures have different supplementary targets. Robot task completion is measured separately.',ha='center',fontsize=10,color='#475569')
    fig.tight_layout(rect=[0,.04,1,.95]);a.output.parent.mkdir(parents=True,exist_ok=True);fig.savefig(a.output,dpi=170);plt.close(fig)
if __name__=='__main__':main()
