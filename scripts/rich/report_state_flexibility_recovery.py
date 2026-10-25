"""Verify saved four-fit evidence and render scientific action-loss figures locally."""
from pathlib import Path
import hashlib
import json
import sys
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
import numpy as np
from lewam.rich_supervision.state_flexibility import CONDITIONS, PASSES, contrasts, epoch_batches
from lewam.rich_supervision.provenance import atomic_json, file_sha256


def main():
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    ev=ROOT/'experiments/rich_supervision/evidence/modal/state-flexibility-recovery-v1'
    r=json.loads((ev/'flexibility/summary.json').read_text())
    receipt=json.loads((ev/'readback.json').read_text())
    assert r['status']=='complete_offline_flexibility_only'
    assert receipt['cloud_result']['result_sha256']==file_sha256(ev/'flexibility/summary.json')
    for entry in receipt['files']:
        if entry['path'].endswith('.json'):
            content=(ev/entry['path']).read_bytes()
            assert len(content)==entry['bytes'] and hashlib.sha256(content).hexdigest()==entry['sha256']
    assert receipt['active_own_containers']==0
    assert all(value=='APP_STATE_STOPPED' for value in receipt['app_states'].values())
    assert r['rollouts']==0 and r['recovery_checkpoints_saved']
    data=json.loads((ev/'flexibility/data.json').read_text())
    ids=[row['episode'] for row in data['identities']['holdout']]
    episodes=r['holdout_episode_order']
    assert len(ids)==240 and len(set(ids))==20 and len(data['identities']['fit'])==960
    assert data['selection']['sha256']==r['selection_sha256']
    assert len(data['state_statistics']['episodes'])==80 and data['state_statistics']['rows']==1920
    expected_order=[hashlib.sha256(np.ascontiguousarray(np.concatenate(epoch_batches(960,e))).tobytes()).hexdigest() for e in range(PASSES)]
    for condition,result in r['conditions'].items():
        assert result['coverage']==[10]*960 and result['updates']==600
        assert result['order_hashes']==expected_order
        assert [point['pass_number'] for point in result['curve']]==[0,2,4,6,8,10]
        assert result['frozen_weights_and_buffers_unchanged']
        losses=np.asarray(result['holdout_losses_by_draw_and_window'])
        assert losses.shape==(4,240) and np.isfinite(losses).all()
        actual=[float(losses[:,np.asarray(ids)==episode].mean()) for episode in episodes]
        assert np.allclose(actual,result['episode_losses'],rtol=0,atol=1e-7)
        recovery=json.loads((ev/f'flexibility/recovery/{condition}.json').read_text())
        assert recovery['completed_passes']==10 and recovery['updates']==600
        assert recovery['selection_sha256']==r['selection_sha256']
    calculated=contrasts({key:value['episode_losses'] for key,value in r['conditions'].items()})
    assert calculated==r['comparisons']
    values={key:np.asarray(r['conditions'][key]['episode_losses']) for key in CONDITIONS}
    # Resample complete episodes; never treat 240 windows or 4 noise draws as independent cases.
    draws=np.random.default_rng(20261025).integers(0,len(episodes),size=(20000,len(episodes)))
    comparisons=dict(frozen_input=values['frozen_image_state']-values['frozen_image_only'],
        block_input=values['block_image_state']-values['block_image_only'])
    comparisons['interaction']=comparisons['block_input']-comparisons['frozen_input']
    paired={name:dict(mean=float(value.mean()),interval95=np.quantile(value[draws].mean(1),[.025,.975]).tolist())
            for name,value in comparisons.items()}
    out=ROOT/'experiments/rich_supervision/figures/state_flexibility_recovery'
    out.mkdir(parents=True,exist_ok=True)
    labels={'frozen_image_only':'Images, backbone frozen','frozen_image_state':'Images + state, backbone frozen',
            'block_image_only':'Images, final block trainable','block_image_state':'Images + state, final block trainable'}
    colors={key:('#BA6223' if key.endswith('image_state') else '#2864A0') for key in CONDITIONS}
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.spines.top':False,
        'axes.spines.right':False,'svg.hashsalt':'state-flexibility-v1'})
    reviewed=[point[metric] for result in r['conditions'].values() for point in result['curve'] for metric in ('fit_probe','holdout')]
    minimum,maximum=min(reviewed),max(reviewed)
    margin=max((maximum-minimum)*.12,1e-5)
    fig,axes=plt.subplots(1,2,figsize=(12,5.4),sharey=True)
    for ax,metric,title in zip(axes,('fit_probe','holdout'),('128-window fixed fitting probe','240 windows from 20 adaptation-holdout episodes')):
        for condition,result in r['conditions'].items():
            points=result['curve']
            ax.plot([p['pass_number'] for p in points],[p[metric] for p in points],
                color=colors[condition],label=labels[condition],linewidth=1.8,
                linestyle='--' if condition.startswith('frozen') else '-',
                marker='o' if condition.endswith('image_only') else 's',markersize=3)
        ax.set(title=title,xlabel='Complete data passes',xlim=(-.15,10.15))
        ax.set_ylim(minimum-margin,maximum+margin);ax.set_xticks([0,2,4,6,8,10]);ax.grid(axis='y',color='#E3E5E8');ax.set_axisbelow(True)
    axes[0].set_ylabel('Action-flow loss (focused y scale; lower is better)')
    handles,legend=axes[0].get_legend_handles_labels()
    fig.legend(handles,legend,loc='upper center',bbox_to_anchor=(.5,.90),ncol=2,frameon=False)
    fig.suptitle('Expanded-data state inputs and final-block adaptation',x=.08,ha='left',y=.99,fontsize=16)
    fig.text(.08,.08,'80 fit episodes / 960 windows; 10 passes; one fitting seed. Four fixed evaluation flow draws per window.',fontsize=9)
    fig.text(.08,.04,'Holdout is from adaptation only: all episodes were seen in source pretraining. No robot success evaluation.',fontsize=9)
    fig.subplots_adjust(left=.08,right=.98,top=.72,bottom=.22,wspace=.16)
    for suffix in ('svg','png'):
        fig.savefig(out/f'learning_curves.{suffix}',dpi=150,metadata={'Date':None} if suffix=='svg' else None)
    plt.close(fig)
    fig,ax=plt.subplots(figsize=(9,4.8))
    names=['frozen_input','block_input','interaction'];y=np.arange(3)
    means=np.asarray([paired[name]['mean'] for name in names])
    intervals=np.asarray([paired[name]['interval95'] for name in names])
    # Percentile bounds need not contain the point estimate; plot explicit endpoints.
    ax.hlines(y,intervals[:,0],intervals[:,1],color='#2864A0',linewidth=2)
    ax.plot(means,y,'o',color='#2864A0');ax.axvline(0,color='#555555',linewidth=1)
    ax.set_yticks(y,['State minus images: frozen','State minus images: final block','Difference between input effects'])
    ax.invert_yaxis();ax.set_xlabel('Difference in action-flow loss; negative favors state inputs')
    ax.set_title('Paired episode contrasts at pass 10',loc='left',fontsize=15,pad=18)
    ax.grid(axis='x',color='#E3E5E8');ax.set_axisbelow(True)
    fig.text(.05,.045,'95% percentile bootstrap over 20 episodes; conditional on this one fitting seed and familiar source data.',fontsize=8)
    fig.subplots_adjust(left=.36,right=.96,top=.80,bottom=.22)
    for suffix in ('svg','png'):
        fig.savefig(out/f'paired_contrasts.{suffix}',dpi=150,metadata={'Date':None} if suffix=='svg' else None)
    plt.close(fig)
    atomic_json(out/'verification.json',dict(status='passed_saved_evidence_checks',paired=paired,
        source_summary_sha256=file_sha256(ev/'flexibility/summary.json'),
        source_readback_sha256=file_sha256(ev/'readback.json'),
        figures={p.name:file_sha256(p) for p in sorted(out.glob('*')) if p.suffix in ('.svg','.png')},
        fitting_seeds=1,bootstrap_unit='episode',bootstrap_resamples=20000,
        robot_success_measured=False,raw_state_extraction_reexecuted=False))
    print(json.dumps(dict(status='verified_and_plotted',paired=paired,source_holdout=r['source_holdout_mean'])))


if __name__=='__main__':main()
