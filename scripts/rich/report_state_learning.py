"""Reproduce a static research figure from the completed CPU learning receipt."""
from pathlib import Path
import hashlib
import json
import sys
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
from lewam.rich_supervision.state_learning import UPDATES,batch_indices,summarize_learning
from lewam.rich_supervision.provenance import atomic_json,file_sha256
import numpy as np


def main():
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    ev=ROOT/'experiments/rich_supervision/evidence/modal/state-information-learning-smoke-v1'
    result=json.loads((ev/'learning/summary.json').read_text())
    readback=json.loads((ev/'readback.json').read_text())
    assert result['status']=='offline_learning_check_only'
    assert readback['cloud_result']['result_sha256']==file_sha256(ev/'learning/summary.json')
    for entry in readback['files']:
        if entry['path'].endswith('.json'):
            data=(ev/entry['path']).read_bytes()
            assert len(data)==entry['bytes'] and hashlib.sha256(data).hexdigest()==entry['sha256']
    assert readback['active_own_containers']==0
    assert all(state=='APP_STATE_STOPPED' for state in readback['app_states'].values())
    assert result['frozen_backbone_and_buffers_unchanged'] and result['rollouts']==0
    assert summarize_learning(result['losses'])['arms']==result['arms']
    data=json.loads((ev/'learning/data.json').read_text())
    assert len(data['identities']['fit'])==16 and len(data['identities']['holdout'])==8
    assert not set(data['selection']['fit_episodes'])&set(data['selection']['holdout_episodes'])
    assert set(data['statistics']['episodes'])==set(data['selection']['fit_episodes'])
    expected=np.zeros(16,int)
    for step in range(UPDATES):expected[batch_indices(16,step)]+=1
    for arm,record in result['records'].items():
        assert record['coverage']==expected.tolist()
        assert [row['update'] for row in record['curve']]==list(range(0,129,16))
        assert record['curve'][0]['fit']==result['losses'][arm]['train_before']
        assert record['curve'][-1]['fit']==result['losses'][arm]['train_after']
        assert record['curve'][-1]['holdout']==result['losses'][arm]['adaptation_holdout_after']
    out=ROOT/'experiments/rich_supervision/figures/state_learning'
    out.mkdir(parents=True,exist_ok=True)
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':11,'axes.spines.top':False,
        'axes.spines.right':False,'svg.hashsalt':'state-learning-v1'})
    fig,axes=plt.subplots(1,2,figsize=(11,5),sharey=True)
    labels={'image_only':'Images only','image_state':'Images + physical state'}
    colors={'image_only':'#2864A0','image_state':'#BA6223'}
    for ax,key,title in zip(axes,('fit','holdout'),('16 fitting windows','8 adaptation-holdout windows')):
        for arm,record in result['records'].items():
            rows=record['curve']
            ax.plot([r['update'] for r in rows],[r[key] for r in rows],
                label=labels[arm],color=colors[arm],linewidth=2,
                marker='o' if arm=='image_only' else 's',markersize=4,
                linestyle='-' if arm=='image_only' else '--')
        ax.set(title=title,xlabel='Optimizer updates',xlim=(-2,132),ylim=(0,.4))
        ax.set_xticks([0,32,64,96,128]);ax.grid(axis='y',color='#E3E5E8')
        ax.set_axisbelow(True)
    axes[0].set_ylabel('Action-flow loss (lower is better)')
    handles,legend=axes[0].get_legend_handles_labels()
    fig.legend(handles,legend,loc='upper center',bbox_to_anchor=(.5,.86),ncol=2,frameon=False)
    fig.suptitle('Fitting loss falls; adaptation-holdout loss rises',x=.08,ha='left',y=.98,fontsize=17)
    fig.text(.08,.08,'One fitting seed; 4 fit episodes and 2 adaptation-holdout episodes. Both groups were seen in source pretraining.',fontsize=9)
    fig.text(.08,.04,'Fixed evaluation noise; action-only diagnostic. These losses are not robot success rates.',fontsize=9)
    fig.subplots_adjust(left=.08,right=.97,top=.72,bottom=.22,wspace=.14)
    fig.savefig(out/'learning_curves.svg',metadata={'Date':None})
    fig.savefig(out/'learning_curves.png',dpi=150)
    plt.close(fig)
    only=result['losses']['image_only'];state=result['losses']['image_state']
    atomic_json(out/'verification.json',dict(status='passed_saved_evidence_checks',
        source_summary_sha256=file_sha256(ev/'learning/summary.json'),
        source_readback_sha256=file_sha256(ev/'readback.json'),
        image_state_holdout_relative_to_image_only=state['adaptation_holdout_after']/only['adaptation_holdout_after']-1,
        coverage_min=int(expected.min()),coverage_max=int(expected.max()),presentations_per_arm=int(expected.sum()),
        figures={name:file_sha256(out/name) for name in ('learning_curves.svg','learning_curves.png')},
        robot_success_measured=False,source_state_extraction_reexecuted=False))
    print(json.dumps(dict(status='verified_and_plotted',losses=result['losses'],output=str(out))))


if __name__=='__main__':main()
