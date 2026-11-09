"""Recompute and plot completed native qualification; no new inference."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from .checkpoints import sha256_file
from .wsp_io import atomic_json


def build(run,report):
    run=Path(run);report=Path(report)
    completion=json.loads((run/'completion.json').read_text())
    if completion['status']!='complete':
        raise ValueError('complete native qualification required')
    rows=json.loads((run/'fault_outcomes.json').read_text())
    if rows!=completion['fault_outcomes'] or len(rows)!=32:
        raise ValueError('fault readback mismatch')
    assets=report.parent/'wsp_qualification_results';assets.mkdir(exist_ok=False)
    summary=dict(status='complete_native_qualification',predictions=completion['predictions'],
        prefix_rollouts=completion['prefix_rollouts'],fault_episodes=completion['fault_episodes'],
        simulator_actions=completion['simulator_actions'],seconds=completion['seconds'],faults={},attention={},
        llm_calls=0,repair_demonstrated=False,root=str(run.resolve()),
        completion_sha256=sha256_file(run/'completion.json'))
    plt.rcParams.update({'font.size':11,'axes.spines.top':False,'axes.spines.right':False})
    fig,axes=plt.subplots(1,2,figsize=(10.6,4.6),sharey=True)
    for ax,identity in zip(axes,('original','rich')):
        own=[r for r in rows if r['identity']==identity]
        groups={kind:[r for r in own if r['variant']==kind] for kind in ('bias_shift','head_suppression')}
        source=sum(r['source_success'] for r in groups['bias_shift'])
        values=[source]+[sum(r['fault_success'] for r in group) for group in groups.values()]
        for kind,group in groups.items():
            if len(group)!=8 or len({r['case_index'] for r in group})!=8:
                raise ValueError('fault panel is not eight unique cases')
            label=group[0]['label']
            summary['faults'][label]=dict(identity=identity,variant=kind,source_successes=source,
                fault_successes=sum(r['fault_success'] for r in group),
                lost=sum(r['source_success'] and not r['fault_success'] for r in group),
                gained=sum(not r['source_success'] and r['fault_success'] for r in group))
        bars=ax.bar(range(3),values,color=['#607786','#c27a2b','#71528d'])
        ax.bar_label(bars,labels=[f'{v}/8' for v in values],padding=4)
        ax.set(xticks=range(3),xticklabels=['Source\n(reused)','Bias\nchange','Head\nsuppression'],
               ylim=(0,9),title='Original LeWAM' if identity=='original' else 'New FIT-rich LeWAM')
    axes[0].set_ylabel('Native task successes / 8 exposed starts')
    fig.suptitle('Controlled changes: qualification, not repair',fontsize=15)
    fig.text(.07,.02,'Fixed first eight discovery starts; unchanged outcomes reused. No LLM or training. No significance claim.',fontsize=9)
    fig.tight_layout(rect=(0,.05,1,.94));fig.savefig(assets/'faults.png',dpi=170);plt.close(fig)
    fig,axes=plt.subplots(1,2,figsize=(10.6,4.5),sharey=True)
    for ax,label in zip(axes,('X','Y')):
        effects=json.loads((run/label/'direction_effects.json').read_text())
        for kind,color,marker in (('targeted','#24638d','o'),('random_norm_matched','#c27a2b','s')):
            group=[r for r in effects if r['kind']==kind]
            ax.plot([r['strength'] for r in group],[r['relative_l2'] for r in group],marker=marker,color=color,
                label='Fixed all-ones direction' if kind=='targeted' else 'Norm-matched random direction')
        ax.set(title='Original' if label=='X' else 'New FIT-rich',xlabel='Edit strength',xticks=[0,.5,1,2,6])
        ax.legend(frameon=False,fontsize=8)
    axes[0].set_ylabel('Relative L2 change in the predicted chunk')
    fig.suptitle('Engineering dose probes on one fixed observation',fontsize=15)
    fig.text(.07,.02,'A prediction change is not a task-success improvement. Directions were fixed before inference.',fontsize=9)
    fig.tight_layout(rect=(0,.06,1,.94));fig.savefig(assets/'directions.png',dpi=170);plt.close(fig)
    maps=[]
    for label in ('X','Y'):
        files=sorted((run/label/'attention/request_0000').glob('*_attention.npz'))
        if len(files)!=96:
            raise ValueError('attention file count mismatch')
        samples=[]
        for file in files:
            block_values=np.zeros((4,4));counts=np.zeros(4)
            with np.load(file) as arrays:
                if len(arrays.files)!=32:
                    raise ValueError('not four blocks by eight flow calls')
                for name in arrays.files:
                    block=int(name.split('_')[0][1:]);a=arrays[name]
                    if not np.isfinite(a).all() or not np.allclose(a.sum(-1),1,atol=1e-5):
                        raise ValueError('invalid reconstructed attention probabilities')
                    # Locked model layout: hist0:2, next state2:3, clean3:8, action8:18.
                    block_values[block]+=a[0,:,8:18,:2].sum(-1).mean(-1)
                    counts[block]+=1
            samples.append(block_values/counts[:,None])
        mean=np.stack(samples).mean(0);maps.append(mean)
        summary['attention'][label]=dict(mean_action_to_history_mass=mean.tolist(),
            snapshots=96,aggregation='mean over action queries, eight flow calls and all shared snapshots; not independent replication')
    fig,axes=plt.subplots(1,2,figsize=(9.4,4.4),sharey=True,layout='constrained')
    for ax,label,values in zip(axes,('Original','New FIT-rich'),maps):
        image=ax.imshow(values,vmin=0,vmax=1,cmap='Blues')
        for i in range(4):
            for j in range(4):
                ax.text(j,i,f'{values[i,j]:.2f}',ha='center',va='center',color='white' if values[i,j]>.55 else '#222222')
        ax.set(title=label,xticks=range(4),yticks=range(4),xlabel='Head')
    axes[0].set_ylabel('Block')
    fig.colorbar(image,ax=axes,label='Action-query attention mass on history tokens',shrink=.8)
    fig.suptitle('Matched-input reconstructed attention; no causal claim',fontsize=13)
    fig.savefig(assets/'attention.png',dpi=170);plt.close(fig)
    atomic_json(assets/'summary.json',summary)
    lines=['# Native WSP qualification results','',
        'Both checkpoint pipelines passed the exact native checks. Fault changes and engineering directions were measured separately; no LLM repair is established.','',
        f"{completion['predictions']} predictions; {completion['prefix_rollouts']} short prefix rollouts; "
        f"{completion['fault_episodes']} fault episodes; {completion['simulator_actions']} simulator actions. "
        f"Elapsed {completion['seconds']:.1f}s. No LLM calls, training or paid jobs.",'',
        'Full checkpoints loaded inside the isolated CPU kernel. Attention-captured predictions reproduce all96 saved chunks per model exactly; sampled non-capture/no-op chunks and short native states/RGB/actions/noise also match exactly. Source hashes remain unchanged.','',
        '![Injected-change outcomes](wsp_qualification_results/faults.png)','',
        '| Source | Change | Source successes | Changed successes | Lost / gained |',
        '|---|---|---:|---:|---:|']
    for row in summary['faults'].values():
        lines.append(f"| {row['identity']} | {row['variant']} | {row['source_successes']}/8 | {row['fault_successes']}/8 | {row['lost']} / {row['gained']} |")
    lines+=['','An injected change is descriptively qualified for the next audit only when lost source successes exceed gains. This is our pilot choice on eight exposed starts, not a significance gate or paper requirement. Keep unqualified changes without increasing their severity after seeing outcomes.','',
        '![Prediction response to engineering directions](wsp_qualification_results/directions.png)','',
        'The direction is a fixed normalized all-ones engineering probe, not an LLM hypothesis. Strength0 is exact identity. Random controls match patch Frobenius norm; coordinate support and maximum change remain separately recorded. These measurements do not assess beneficial control.','',
        '![Attention on identical observations](wsp_qualification_results/attention.png)','',
        'Each policy encodes the same RGB independently. Attention is reconstructed from executed Q/K and masks; its capture does not alter action predictions. Averaging over both source trajectories and flow calls is descriptive. Own-encoder differences do not isolate visual-representation changes from transformer changes, and attention patterns alone are not causal evidence.','',
        f'Full artifacts: `{run.resolve()}`. [Summary](wsp_qualification_results/summary.json).',
        'Original and new FIT-rich identities remain separate; the lost historical D checkpoint and Paper1 results are unchanged.']
    report.write_text('\n'.join(lines)+'\n')
    atomic_json(run/'report_receipt.json',dict(report_sha256=sha256_file(report),
        outputs={p.name:sha256_file(p) for p in assets.iterdir()},independent_array_and_outcome_checks=True))


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--run',type=Path,required=True)
    parser.add_argument('--report',type=Path,required=True)
    build(**vars(parser.parse_args()))
