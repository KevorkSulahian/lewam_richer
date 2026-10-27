"""Visualize corrected fit/development geometry and stage evidence."""
from pathlib import Path
import json

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
SOURCE = ROOT.parent/'artifacts/research_v2/corrected_label_evidence_v2'
OUT = ROOT/'experiments/rich_supervision/research_v2/corrected_label_evidence/corrected_label_evidence_v2'
LABELS = {'trunk_mean': 'Trunk mean', 'trunk_grid_2x2': 'Trunk 2×2 grid', 'keypoint_mean': 'Keypoint mean',
          'keypoint_maps': 'Keypoint maps', 'preprojector': 'Pre-projector', 'latent': 'Projected latent',
          'transformer_0': 'Transformer 0', 'transformer_1': 'Transformer 1', 'transformer_2': 'Transformer 2',
          'transformer_3': 'Transformer 3', 'privileged_state': 'Privileged state'}


def main():
    results = json.loads((SOURCE/'results.json').read_text())
    reconciliation = json.loads((SOURCE/'reconciliation.json').read_text())
    features = list(results['geometry'])
    plt.rcParams.update({'font.size': 9, 'axes.spines.top': False, 'axes.spines.right': False})
    fig, axes = plt.subplots(2, 2, figsize=(14, 11))
    ax = axes[0, 0]
    y = np.arange(len(features))
    for i, (kind, color) in enumerate((('ridge', '#ba8423'), ('mlp', '#2765a5'))):
        values = [results['geometry'][f][kind]['subsets']['pooled']['episode_mse'] for f in features]
        ax.barh(y+(i-.5)*.34, values, .3, label=kind.upper(), color=color)
    previous = results['geometry']['trunk_mean']['ridge']['baselines']['pooled']['previous']['episode_mse']
    mean = results['geometry']['trunk_mean']['ridge']['baselines']['pooled']['fit_mean']['episode_mse']
    ax.axvline(previous, color='#555555', linestyle='--', label=f'Causal previous ({previous:.4f})')
    ax.set_yticks(y, [LABELS[f] for f in features]); ax.invert_yaxis()
    ax.set(title=f'A. Corrected current-state geometry · fit-mean baseline {mean:.3f}',
           xlabel='Development episode-mean normalized MSE · lower is better', xlim=(0, .42))
    ax.legend(frameon=False)
    ax = axes[0, 1]
    x = np.arange(len(features)); width=.36
    ax.bar(x-width/2, [results['stage'][f]['linear']['subsets']['pooled']['accuracy'] for f in features], width, label='Linear accuracy', color='#ba8423')
    ax.bar(x+width/2, [results['stage'][f]['mlp']['subsets']['pooled']['accuracy'] for f in features], width, label='Nonlinear accuracy', color='#2765a5')
    ax.set_xticks(x, [LABELS[f] for f in features], rotation=55, ha='right')
    ax.set(title='B. Corrected current-stage classification', ylabel='Development row accuracy', ylim=(.75, 1.))
    ax.legend(frameon=False)
    ax = axes[1, 0]
    populations = ['ordinary', 'corrective_prefix', 'post_takeover']
    labels = ['Ordinary', 'Corrective prefix', 'Post-takeover']
    best = 'trunk_grid_2x2'
    x = np.arange(3); width=.27
    for i, (metric, color) in enumerate((('accuracy', '#2765a5'), ('macro_f1', '#68a37b'))):
        values = [results['stage'][best]['mlp']['subsets'][p][metric] for p in populations]
        bars = ax.bar(x+(i-.5)*width, values, width, color=color, label=metric.replace('_', ' ').title())
        ax.bar_label(bars, fmt='%.3f', fontsize=8)
    ax.set_xticks(x, [f'{label}\n{reconciliation[p]["development_rows"]} rows' for p, label in zip(populations, labels)])
    ax.set(title='C. Best visual nonlinear stage readout by source population', ylim=(.75, 1.))
    ax.legend(frameon=False)
    ax = axes[1, 1]
    support = [reconciliation[p]['current_support'] for p in populations]
    bottom = np.zeros(3)
    for stage, (name, color) in enumerate((('Ungrasped', '#aaaaaa'), ('Grasped', '#ba8423'), ('Raised', '#2765a5'), ('On peg', '#68a37b'))):
        values = np.array([row[str(stage)] for row in support])
        ax.bar(x, values, bottom=bottom, label=name, color=color)
        bottom += values
    ax.set_xticks(x, labels)
    ax.set(title='D. Corrected development class support', ylabel='Rows')
    ax.legend(frameon=False, ncol=2)
    fig.suptitle('Label-only correction: identical cached features, fit/development rows only', fontsize=14, fontweight='bold')
    fig.text(.01, .01, 'Pooled fit schedules and development-only selection/calibration. Prefix rows are not expert corrections. No audit rescoring or task-success claim.', fontsize=9)
    fig.tight_layout(rect=(0, .035, 1, .96))
    fig.savefig(OUT/'corrected_label_results.png', dpi=180)
    plt.close(fig)


if __name__ == '__main__':
    main()
