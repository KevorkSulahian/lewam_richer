"""Rebuild the scientific diagnostic figure and source-backed Git report."""
from pathlib import Path
import json
import sys
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from lewam.rich_supervision.rss_study import RUN_ID


def main():
    exp=ROOT/'experiments/rich_supervision'
    evidence=exp/'evidence/modal'/RUN_ID/'diagnostics-v1'
    r=json.loads((evidence/'diagnostics.json').read_text())
    assert r['status']=='complete' and r['gate']['passed']
    fig,axes=plt.subplots(1,3,figsize=(15,4.6),layout='constrained')
    fig.suptitle('TRAIN-only diagnostics: learning and native routing work; performance improvement remains untested',fontsize=13)
    h=r['tiny_history']
    axes[0].plot([v['step'] for v in h],[v['fixed_noise_action_loss'] for v in h],marker='o',color='#176f9b')
    axes[0].set(xlabel='Discarded optimization steps',ylabel='Fixed-noise action loss (log scale)',yscale='log',title='Eight examples can be memorized')
    axes[0].text(.05,.08,'99.6% lower loss\nNo rollout or generalization claim',transform=axes[0].transAxes,fontsize=9)
    labels=['BN buffers\nonly','Weights\nonly','Both']
    for i,arm in enumerate(('control','corrective')):
        rows=[x for x in r['batchnorm']['records'] if x['arm']==arm and not (x['weights']==x['bn_buffers']=='source')]
        axes[1].bar(np.arange(3)+(i-.5)*.34,[x['normalized_action_rmse_from_frozen'] for x in rows],width=.34,
            label='Ordinary +20' if i==0 else 'Corrective +20',color=('#176f9b','#c46a32')[i])
    axes[1].set(xticks=np.arange(3),xticklabels=labels,ylabel='Action RMSE from frozen (normalized)',title='Weights and BN both change actions',ylim=(0,.17))
    axes[1].legend(frameon=False,fontsize=8,loc='upper left')
    vals=[x['audit_mse'] for x in r['observability_readouts']['records']]+[r['observability_readouts']['mean_action_baseline_audit_mse']]
    axes[2].bar(['Frozen visual\nreadout','Privileged state\nreadout','Mean-action\nfloor'],vals,color=['#176f9b','#c46a32','#999999'])
    axes[2].set(ylabel='Normalized action MSE',title='Visual features contain useful information',ylim=(0,1.15))
    for i,v in enumerate(vals): axes[2].text(i,v+.025,f'{v:.3f}',ha='center',fontsize=10)
    for ax in axes:
        ax.spines[['top','right']].set_visible(False)
        ax.tick_params(labelsize=9)
    path=exp/'figures/rss_diagnostics.png'
    fig.savefig(path,dpi=170)
    fig.savefig(path.with_suffix('.pdf'))
    plt.close(fig)
    ratio=r['tiny_memorization']['final_initial_ratio']
    text=f'''# RSS study: the native model passes basic learning and routing checks

**Measured:** all eight diagnostic gates passed. Action loss on eight fixed TRAIN
examples decreased from{h[0]['fixed_noise_action_loss']:.6f} to{h[-1]['fixed_noise_action_loss']:.6f}
({100*(1-ratio):.2f}% reduction) over400 discarded action-only updates. No new task
success score, deployable checkpoint, or generalization improvement is claimed.

![Measured diagnostic comparison](figures/rss_diagnostics.png)

## What this resolves

- Source/crop/action/history identities and native loss/gradient repeatability passed.
  Both encoder and nonencoder parameters updated. This argues against a basic
  inability to optimize or broken shared image-to-action path.
- Changing clean demonstrated actions changed world outputs but changed action
  outputs by exactly0. Changing future-state slots also changed actions by0;
  changing observation history changed action outputs. This is the intended
  native mask. Direct action inference does not plan through predicted futures.
- BN-only changes produced normalized action RMSE0.123/0.085 from frozen for
  ordinary/corrective checkpoints. Weight-only changes produced0.107/0.131.
  These are output sensitivities on32 TRAIN observations, not success effects.
  Source BN with tuned corrective weights had demo RMSE0.403 versus0.398 with
  its tuned BN. Restoring BN alone is not an established remedy.
- On12 whole TRAIN trajectories held out from probe fitting, visual readout MSE
  was0.136, privileged-state readout0.275, and mean-action floor1.001. Ridge
  coefficients were selected on12 separate TRAIN trajectories after fitting96.
  This shows accessible information in frozen visual features; it does not show
  images dominate privileged state, or that contact information is fully observable.

## Limits and prospective decision

The tiny optimization freezes BN/dropout behavior and optimizes action loss only;
it cannot validate a large mixed-objective fine-tune. The probes are linear and
have different information/representations; the visual encoder was pretrained on
all120 TRAIN demos, including the12 probe-audit demos. Neither probe is a policy.
Original validation and TEST are not used by these checks. Shared initialization
loads existing prepared arrays, but sampled diagnostic rows are TRAIN-allowlisted.

Proceed to a bounded paired controller qualification. Keep native routing and
images-only inference. Future factorial fits will use **source BN running buffers
frozen in every arm**, while affine parameters stay trainable. This removes a
known source of output drift as a shared design choice, not a claim that it raises
success. Keep the original recorded regressions unchanged and visible.

Raw diagnostic runtime:{r['seconds']:.1f}s; outer worker runtime53.8s.
Maximum initial compute reservation$2.12 plus$5 overhead reserve is not an invoice.
The$300 total-study ceiling and$40 extension reserve remain in force.

[Exact evidence](evidence/modal/{RUN_ID}/diagnostics-v1/diagnostics.json) ·
[Prospective protocol](RSS_STUDY_RUN.md) · [Related work](RSS_RELATED_WORK.md).
Source checkpoints and full evidence persist on Modal Volume
`lewam-rich-supervision-storage`; no benchmark inference or TEST access occurred.
'''
    (exp/'RSS_DIAGNOSTICS_REPORT.md').write_text(text)


if __name__=='__main__': main()
