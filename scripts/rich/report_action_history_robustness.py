"""Visualize the completed frozen action-history robustness analysis."""
from pathlib import Path
import json

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
SOURCE = ROOT.parent/'artifacts/research_v2/action_history_robustness_v5'
OUT = ROOT/'experiments/rich_supervision/research_v2/action_history_robustness_evidence/action_history_robustness_v5'
MODELS = [('persistence', 'Persistence', '#999999'), ('history', 'History-only MLP', '#555555'),
          ('matched', 'History-only residual ridge', '#ba8423'), ('visual', 'Visual + history residual ridge', '#2765a5')]


def main():
    results = json.loads((SOURCE/'results.json').read_text())
    scores = results['results']
    plt.rcParams.update({'font.size': 10, 'axes.spines.top': False, 'axes.spines.right': False})
    fig, axes = plt.subplots(2, 2, figsize=(13, 10))
    ax = axes[0, 0]
    for model, label, color in MODELS:
        ax.plot([0, .1, .25, .5], [scores[c]['post_takeover']['mse'][model]
                for c in ('clean', 'noise_0.10', 'noise_0.25', 'noise_0.50')], marker='o', label=label, color=color)
    ax.set(title='A. Ten-draw mean error under action noise', xlabel='Noise multiplier × fit-only per-dimension SD',
           ylabel='Episode-mean normalized action MSE', ylim=(0, .45))
    ax.legend(frameon=False, fontsize=9)
    ax = axes[0, 1]
    x = np.arange(3)
    width = .19
    for i, (model, label, color) in enumerate(MODELS):
        values = [scores[c]['post_takeover']['mse'][model] for c in ('missing', 'delayed_2', 'delayed_4')]
        bars = ax.bar(x+(i-1.5)*width, values, width, label=label, color=color)
        ax.bar_label(bars, fmt='%.3f', fontsize=8, padding=2)
    ax.set_xticks(x, ['Missing (zero)', 'Delayed t−2', 'Delayed t−4'])
    ax.set(title='B. Missing and delayed previous actions', ylabel='Episode-mean normalized action MSE', ylim=(0, 2.1))
    ax = axes[1, 0]
    groups = [('post/action_change/sharp', 'Sharp change'), ('post/action_change/smooth', 'Smooth change'),
              ('post/source/shared_success', 'Shared success'), ('post/source/progress_only', 'Progress only'),
              ('post/physical/transition', 'Physical transition'), ('post/physical/stable', 'Physically stable')]
    y = np.arange(len(groups))
    for i, (model, label, color) in enumerate(MODELS):
        ax.barh(y+(i-1.5)*.18, [scores['noise_0.50'][g]['mse'][model] for g, _ in groups], .16, label=label, color=color)
    ax.set_yticks(y, [f'{label}\n{scores["noise_0.50"][g]["rows"]} rows / {scores["noise_0.50"][g]["episodes"]} episodes' for g, label in groups])
    ax.invert_yaxis()
    ax.set(title='C. Fixed subgroups at 0.50 noise', xlabel='Episode-mean normalized action MSE', xlim=(0, .9))
    ax = axes[1, 1]
    conditions = ['noise_0.10', 'noise_0.25', 'noise_0.50']
    ax.bar(x, [np.mean([r['action_clip_rate'] for r in results['clipping'][c]]) for c in conditions], color='#7868a5')
    ax.set_xticks(x, ['0.10', '0.25', '0.50'])
    ax.set(title='D. Native-range action clipping', xlabel='Noise multiplier', ylabel='Fraction of row × dimension × seed values', ylim=(0, .1))
    for i, c in enumerate(conditions):
        value = np.mean([r['action_clip_rate'] for r in results['clipping'][c]])
        ax.text(i, value+.002, f'{100*value:.2f}%', ha='center')
    fig.suptitle('Post-takeover development windows: 167 rows from 24 source episodes', fontsize=14, fontweight='bold')
    fig.text(.01, .01, 'Saved readouts; no refitting. Development-only descriptive results. Ten noise draws are averaged within rows before episode aggregation.', fontsize=9)
    fig.tight_layout(rect=(0, .035, 1, .96))
    fig.savefig(OUT/'robustness_results.png', dpi=180)
    plt.close(fig)


if __name__ == '__main__':
    main()
