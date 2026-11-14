"""Paper 2 figure from committed results only (panel_stage1_results.json, pilot_results.json). $0, no GPU.

Usage (from lewam/): <python with matplotlib> docs/rss2027_paper2/make_paper_figures.py
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
CORE = HERE.parents[1] / 'experiments/weight_space_repair/paper2_core_20261113'
panel = json.loads((CORE / 'panel_stage1_results.json').read_text())['endpoints']
pilot = json.loads((CORE / 'pilot_results.json').read_text())['sessions']
INK, MUTE, BAND = '#222222', '#8a847e', '#efede9'
plt.rcParams.update({'font.family': 'serif', 'font.serif': ['Times New Roman', 'Times', 'DejaVu Serif'],
                     'font.size': 7.5, 'pdf.fonttype': 42, 'axes.edgecolor': '#cccccc'})


def practice(session):
    f = [x for x in pilot[session]['forward_requests'] if x['kind'] == 'rollout' and x.get('outcomes')
         and any('edited' in v for v in x['outcomes'].values())][-1]['outcomes'].values()
    return sum(v['original']['success'] for v in f), sum(v['edited']['success'] for v in f), len(f)


rows = {'original': [('original_E', 'E edit', True), ('original_E_B0', 'B random', False),
                     ('C_original_r0', 'C bias calib.', False), ('D_original_s0', 'D gradient', False)],
        'rich': [('rich_E', 'E edit', True), ('rich_F', 'F edit', True), ('rich_E_B0', 'B random (E)', False),
                 ('rich_F_B0', 'B random (F)', False), ('C_rich_r0', 'C bias calib.', False),
                 ('D_rich_s0', 'D gradient', False)]}
fig, axes = plt.subplots(2, 1, figsize=(3.45, 2.75), sharex=True,
                         gridspec_kw=dict(height_ratios=[4, 6], hspace=0.35))
for ax, src in zip(axes, rows):
    a = panel[f'A_{src}']
    ax.axvspan(*(x * 100 for x in a['wilson95']), color=BAND, lw=0)
    ax.axvline(a['rate'] * 100, color=MUTE, lw=0.8, ls=(0, (2, 2)))
    for i, (lab, name, llm) in enumerate(rows[src]):
        r = panel[lab]; c = INK if llm else MUTE
        ax.plot([x * 100 for x in r['wilson95']], [i, i], color=c, lw=1.3, solid_capstyle='round')
        ax.plot(r['rate'] * 100, i, 'o', ms=4.5, color=c, mec='white', mew=0.8)
        v = r['vs_A']; txt = f"+{v['repairs']}/$-${v['regressions']}"
        if llm:
            k0, k1, n = practice(lab)
            txt += f"   practice {k0}/{n}$\\to${k1}/{n}"
        ax.text(91.5, i, txt, va='center', fontsize=6.5, color=c)
    ax.set_yticks(range(len(rows[src])))
    ax.set_yticklabels([n for _, n, _ in rows[src]])
    for t, (_, _, llm) in zip(ax.get_yticklabels(), rows[src]):
        t.set_color(INK if llm else MUTE); t.set_fontweight('bold' if llm else 'normal')
    ax.set_ylim(len(rows[src]) - 0.5, -0.7); ax.set_xlim(50, 90)
    ax.set_title(f"{src} source (A: {a['successes']}/100)", loc='left', fontsize=7.5, pad=2)
    for s in ('top', 'right', 'left'):
        ax.spines[s].set_visible(False)
    ax.tick_params(length=0)
axes[1].set_xlabel('success on panel starts 0–99 (%), Wilson 95%')
fig.savefig(HERE.parent.parent.parent / 'artifacts' / 'paper2_paper_build' / 'panel_preview.png', dpi=250, bbox_inches='tight'); fig.savefig(HERE / 'panel.pdf', bbox_inches='tight', pad_inches=0.02)
print('wrote', HERE / 'panel.pdf')
