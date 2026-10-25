"""Read-only diagnosis from completed outcomes, fit histories and source selection."""
from pathlib import Path
import json,sys
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
import numpy as np
from lewam.rich_supervision.provenance import atomic_json,file_sha256,utc_now
from lewam.rich_supervision.rss_metrics import case_interval
from lewam.rich_supervision.rss_fitting import ARMS,FIT_SEEDS,fit_key


def main():
    exp=ROOT/'experiments/rich_supervision';ev=exp/'evidence/modal/rss-progress-20261024-v1'
    results_path=exp/'rss_publication/results.json';results=json.loads(results_path.read_text());selection_path=ev/'development_selection.json';selection=json.loads(selection_path.read_text())
    assert results['status']=='passed' and results['native_final_checks']==results['verified_recordings']==1900
    source_paths=[results_path,selection_path,ev/'preparation-v1/manifest.json',ev/'collection-v1/records.json']
    histories={};trends={}
    for arm in ARMS:
        key=fit_key(arm,7,5 if arm in ('C','D') else 0);path=ev/'fits'/key/'history.json';h=json.loads(path.read_text());source_paths.append(path)
        assert [r['pass_number'] for r in h]==list(range(1,11));histories[arm]=h
        trends[arm]=dict(fit_key=key,train_action_loss={str(r['pass_number']):r['training']['act'] for r in h},
            legacy_validation_action_loss={str(r['pass_number']):r['legacy_validation']['act'] for r in h},
            first_to_fifth_train_change=(h[4]['training']['act']/h[0]['training']['act']-1)*100,
            first_to_fifth_validation_change=(h[4]['legacy_validation']['act']/h[0]['legacy_validation']['act']-1)*100,
            first_to_tenth_train_change=(h[9]['training']['act']/h[0]['training']['act']-1)*100,
            first_to_tenth_validation_change=(h[9]['legacy_validation']['act']/h[0]['legacy_validation']['act']-1)*100,
            fifth_pass_min_case_exposure=h[4]['minimum_case_exposure'],fifth_pass_max_case_exposure=h[4]['maximum_case_exposure'])
    d=trends['D'];scores=selection['scores'];d_options=[dict(weight=int(w),passes=int(p),success=v['D']) for w,options in scores.items() for p,v in options.items()]
    best=max(d_options,key=lambda x:(x['success'],-x['passes'],-x['weight']))
    selected=selection['selected'];selected_d=next(r for r in d_options if r['passes']==selected['passes'] and r['weight']==selected['preservation_weight'])
    collection=json.loads((ev/'collection-v1/records.json').read_text());pairs=[r for r in collection if r['pair']]
    successes={arm:sum(next(x for x in r['pair'] if x['arm']==arm)['qualified_success'] for r in pairs) for arm in ('reset','progress')}
    paired=sum(all(t['qualified_success'] for t in r['pair']) for r in pairs)
    arrays={}
    for arm in ARMS:
        per_seed=[]
        for seed in FIT_SEEDS:
            key=fit_key(arm,seed,5 if arm in ('C','D') else 0);noise_rows=[]
            for noise in (9107001,9107002):
                path=ev/'evaluations'/f'confirmation_{key}_p5_n{noise}'/'outcome.json';row=json.loads(path.read_text());source_paths.append(path)
                assert row['status']=='passed' and row['episodes']==50
                noise_rows.append([r['success'] for r in row['records']])
            per_seed.append(np.asarray(noise_rows,float).T)
        arrays[arm]=np.asarray(per_seed)
    contrasts={}
    for name,left,right in [('preservation_on_progress','D','B'),('preservation_on_reset','C','A'),('source_without_preservation','B','A'),('source_with_preservation','D','C')]:
        per_case=(arrays[left]-arrays[right]).mean((0,2));contrasts[name]=dict(difference=float(per_case.mean()),paired_case_interval=case_interval(per_case),exploratory_not_multiplicity_adjusted=True)
    evidence=dict(status='read_only_completed_study_diagnosis',created_at=utc_now(),training_or_policy_runs_submitted=0,
        histories=trends,contrasts=contrasts,source_completions=successes,paired_selected=paired,
        progress_only_successes_excluded=successes['progress']-paired,selected_setting=selected_d,best_D_development_setting=best,
        D_selected_pass_supplementary_presentations=histories['D'][4]['supplementary_presentations']*5,
        limitations=['Loss populations differ; compare trends within each arm, not training loss magnitudes across arms.',
            'Legacy offline validation differs from fresh development/confirmation.',
            'Only one pretrained source; confirmation contrasts condition on three continuation seeds.',
            'Preservation/source contrasts are exploratory; no causal mechanism proved.',
            'D-only development peak is not a measured alternative confirmation score; no retuning on opened confirmation.'],
        sources={str(p.relative_to(ROOT)):file_sha256(p) for p in source_paths})
    atomic_json(ev/'transfer_diagnosis.json',evidence)
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({'font.size':10,'axes.unicode_minus':False,'pdf.use14corefonts':True})
    fig,axes=plt.subplots(1,3,figsize=(15,4.6),layout='constrained')
    labels=['Frozen','Ordinary','Progress','Progress\n+ preserve'];values=[results['frozen_success'],results['arms']['ordinary']['success'],results['arms']['B']['success'],results['arms']['D']['success']]
    axes[0].bar(labels,np.asarray(values)*100,color=['#666666','#7f9e9f','#c46a32','#176f9b']);axes[0].set(ylim=(0,100),ylabel='Completion (%)',title='Correction adaptation lowered completion')
    for i,v in enumerate(values):axes[0].text(i,v*100+2,f'{v:.0%}',ha='center')
    h=histories['D'];epochs=[r['pass_number'] for r in h]
    for name,label,color in [('training','Mixed TRAIN action loss','#176f9b'),('legacy_validation','Legacy VAL action loss','#c46a32')]:
        vals=np.asarray([r[name]['act'] for r in h]);axes[1].plot(epochs,vals/vals[0]*100,'o-',label=label,color=color,markersize=3)
    axes[1].axvline(5,color='#999999',linestyle='--',label='Selected endpoint');axes[1].set(ylim=(0,110),xticks=[1,2,5,10],xlabel='Full training passes',ylabel='Loss as % of pass1 (lower is better)',title='D, seed7: fitting improves, transfer stalls');axes[1].legend(fontsize=8,loc='lower left')
    for w,color in [('1','#176f9b'),('5','#c46a32')]:
        axes[2].plot([2,5,10],[scores[w][str(p)]['D']*100 for p in (2,5,10)],'o-',color=color,label=f'Preservation weight {w}')
    axes[2].scatter([5],[selected_d['success']*100],marker='s',s=100,facecolors='none',edgecolors='black',label='Common selected setting',zorder=4)
    axes[2].set(ylim=(0,100),xticks=[2,5,10],xlabel='Full training passes',ylabel='D development completion (%)',title='Selection optimized the four-arm mean');axes[2].legend(fontsize=8,loc='lower left')
    for ax in axes:ax.spines[['top','right']].set_visible(False)
    fig.suptitle('Measured evidence; the exact cause of the regression remains unresolved',fontsize=13)
    figures=exp/'figures';figures.mkdir(exist_ok=True);fig.savefig(figures/'rss_transfer_diagnosis.png',dpi=170);fig.savefig(figures/'rss_transfer_diagnosis.pdf');plt.close(fig)
    report=f'''# Why the correction study did not beat frozen

The strongest supported interpretation is that corrective adaptation changed a
strong existing policy in ways that did not transfer reliably. The experiment
does not identify a single proven cause, and passing engineering checks does not
exclude every possible implementation defect.

![Measured diagnostic evidence](figures/rss_transfer_diagnosis.png)

## What the controls establish

| Comparison | Completion | Interpretation |
|---|---:|---|
| Frozen → ordinary continuation |82% →80% | Ordinary updating stayed near source performance. |
| Progress corrections without/with preservation |69% →75% | Preservation mitigated degradation descriptively. |
| Reset corrections without/with preservation |67.7% →73% | Same direction with the other source. |

The source effect is much smaller after learning: B−A is+1.3 points and D−C+2.0.
These are exploratory contrasts, not a proven causal account. Full paired
intervals and fit-seed effects remain in [verified results](rss_publication/results.json).
The primary D−frozen interval includes zero; no improvement was demonstrated.

## What the loss and exposure records show

For D at seed7/weight5, action-training loss fell from{h[0]['training']['act']:.3f}
to{h[4]['training']['act']:.3f} by the selected fifth pass ({d['first_to_fifth_train_change']:.1f}%).
Legacy validation moved from{h[0]['legacy_validation']['act']:.3f} to
{h[4]['legacy_validation']['act']:.3f} ({d['first_to_fifth_validation_change']:.1f}%).
From pass2 to pass10, validation drifted from{h[1]['legacy_validation']['act']:.3f}
to{h[9]['legacy_validation']['act']:.3f} while training kept decreasing. This is
consistent with weak generalization/overfitting, not proof of a single mechanism.
Training combines ordinary and corrective targets; validation is a different
legacy cohort. Raw losses must not be compared across arms as equivalent mixtures.

All ordinary TRAIN starts were visited once per pass. At five passes,28,640
supplementary presentations came from131 paired correction cases across93 TRAIN
initializations, with each case sampled{d['fifth_pass_min_case_exposure']}–{d['fifth_pass_max_case_exposure']} times.
These are repeatedly sampled, overlapping windows, not28,640 independent rescues.
More updates alone do not create additional independent situations.

## Design weaknesses and hypotheses

1. **Successful privileged control is not a proven learnable training target.**
   The teacher uses exact simulator geometry, grasp information and internal
   controller phase/history. The deployed student receives two camera frames.
   We have not established that these observations distinguish every teacher
   decision, or that its action style fits the source policy's distribution.
   This is a hypothesis; frozen82% shows the base task is often solvable from images.
2. **We discarded part of the teacher advantage to make a matched comparison.**
   Progress succeeded on190 cases, but only131 joint successes entered fitting.
   The59 progress-only successes were excluded. This isolates source behavior on
   shared states; it does not test the benefit of expanding recovery coverage.
3. **Preservation constrains old TRAIN histories, not every deployment state.**
   It reduced the observed loss of task success, but did not restore frozen's
   average. Full-network updates can still change behavior elsewhere; a
   layer-freezing comparison has not been run in this study.
4. **Common factorial selection is not D-only performance tuning.**
   The protocol selected five passes/weight5 using mean A/B/C/D development
   completion. D itself peaked at five passes/weight1 (83.3% development), versus
   78.3% at the common setting. This may cost performance, but the five-point
   difference could be noise on30 starts. Weight1 has NOT been tested in the
   locked confirmation; it cannot be declared an improvement after the fact.

## What to do differently

Before another long training run, audit the corrective TRAIN targets: image/action
alignment, action scale, teacher/student action disagreement, hidden phase
requirements and competing gradients with ordinary demonstrations. Existing
alignment/normalization/gradient checks passed, so any remaining suspicion should
be measured rather than assumed. Then use development-only pilots to compare
smaller correction influence, a frozen encoder/smaller trainable subset, and
D-specific selection against an ordinary-data control. These are proposed tests,
not validated remedies. Confirmation is already opened and must not become the
new tuning set. No training, new inference or GPU job was launched for this diagnosis.

[Exact calculations and input hashes](evidence/modal/rss-progress-20261024-v1/transfer_diagnosis.json)
· [Training objective](../../lewam/rich_supervision/rss_training.py)
· [Locked study results](RSS_RESULTS_SUMMARY.md)
'''
    (exp/'RSS_TRANSFER_DIAGNOSIS.md').write_text(report)
    print(json.dumps(dict(status='complete',D_train_change_percent=d['first_to_fifth_train_change'],D_validation_change_percent=d['first_to_fifth_validation_change'],best_D_development=best,selected_D_development=selected_d,training_or_policy_runs=0)),flush=True)


if __name__=='__main__':main()
