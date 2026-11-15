"""Paper 2 figures from committed results only (panel_stage1_results.json, panel_replication_results.json,
replication_sessions.json, pilot_results.json, edit_footprints.json). $0, no GPU. Writes panel.pdf, footprint.pdf, workflow.pdf.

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
plt.rcParams.update({'font.family': 'serif', 'font.serif': ['STIXGeneral', 'DejaVu Serif'], 'mathtext.fontset': 'stix',
                     'font.size': 7.5, 'pdf.fonttype': 42, 'axes.edgecolor': '#cccccc'})


repl = json.loads((CORE / 'panel_replication_results.json').read_text())['endpoints']
panel = {**panel, **{k: v for k, v in repl.items() if k != 'A_rich'}}
repl_sessions = json.loads((CORE / 'replication_sessions.json').read_text())['sessions']


def practice(session):
    if session in repl_sessions:
        p = repl_sessions[session]['practice']
        return p['original'], p['edited'], p['n']
    f = [x for x in pilot[session]['forward_requests'] if x['kind'] == 'rollout' and x.get('outcomes')
         and any('edited' in v for v in x['outcomes'].values())][-1]['outcomes'].values()
    return sum(v['original']['success'] for v in f), sum(v['edited']['success'] for v in f), len(f)


rows = {'original': [('original_E', 'E #1', True), ('C_original_r0', 'C bias calib.', False),
                     ('D_original_s0', 'D gradient', False)],
        'rich': [('rich_E', 'E #1', True), ('rich_E_r2', 'E #2', True), ('rich_E_r3', 'E #3', True),
                 ('rich_F', 'F #1', True), ('rich_F_r2', 'F #2', True), ('rich_F_r3', 'F #3', True),
                 ('C_rich_r0', 'C bias calib.', False), ('D_rich_s0', 'D gradient', False)]}
fig, axes = plt.subplots(2, 1, figsize=(3.45, 3.0), sharex=True,
                         gridspec_kw=dict(height_ratios=[3, 8], hspace=0.32))
for ax, src in zip(axes, rows):
    a = panel[f'A_{src}']
    ax.axvspan(*(x * 100 for x in a['wilson95']), color=BAND, lw=0)
    ax.axvline(a['rate'] * 100, color=MUTE, lw=0.8, ls=(0, (2, 2)))
    for i, (lab, name, llm) in enumerate(rows[src]):
        r = panel[lab]; c = INK if llm else MUTE
        ax.plot([x * 100 for x in r['wilson95']], [i, i], color=c, lw=1.3, solid_capstyle='round')
        if llm:  # its norm-matched random control (B), same row
            ax.plot(panel[f'{lab}_B0']['rate'] * 100, i, 'D', ms=3.6, mfc='white', mec=MUTE, mew=0.9, zorder=3)
        ax.plot(r['rate'] * 100, i, 'o', ms=4.5, color=c, mec='white', mew=0.8, zorder=4)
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
fig.savefig(HERE / 'panel.pdf', bbox_inches='tight', pad_inches=0.02)
print('wrote', HERE / 'panel.pdf')


# ---- where each edit sits (Fig. footprint) --------------------------------------------------
fp = json.loads((HERE / 'edit_footprints.json').read_text())
fig, axes = plt.subplots(3, 1, figsize=(3.45, 1.95), gridspec_kw=dict(hspace=1.25))
for ax, (s, v) in zip(axes, fp.items()):
    col = v['column_norms']; idx = [i for i, x in enumerate(col) if x > 0]; n = len(col)
    ax.bar(idx, [col[i] for i in idx], width=max(1.0, n / 130), color=INK, lw=0)
    ax.set_xlim(-2, n + 1); ax.set_ylim(0, max(col) * 1.45); ax.set_yticks([])
    short = v['tensor'].replace('blocks.3.', '')
    unit = 'hidden neuron' if n == 768 else 'input dimension, 0–191 (head 0 = dims 0–47)'
    ax.set_title(f"{s.replace('_', '/')}: {short}, {v['entries']:,} entries in {len(idx)} columns, "
                 f"$\\|\\Delta\\|_2$={v['l2']:.2f}", loc='left', fontsize=6.6, pad=2)
    ax.set_xlabel(unit if n != 768 else f'{unit} (0–{n - 1})', fontsize=6.2, color=MUTE, labelpad=1)
    ax.tick_params(length=0, labelsize=6.2, colors=MUTE)
    for sp in ('top', 'right', 'left'):
        ax.spines[sp].set_visible(False)
    if len(idx) <= 8:
        groups = []
        for i in idx:
            (groups[-1].append(i) if groups and i - groups[-1][-1] < 25 else groups.append([i]))
        for g in groups:
            ax.text(sum(g) / len(g), max(col[i] for i in g) * 1.03, ', '.join(map(str, g)), fontsize=5.6,
                    color=MUTE, ha='center', va='bottom')
fig.savefig(HERE / 'footprint.pdf', bbox_inches='tight', pad_inches=0.02)

# ---- study workflow (Fig. workflow) ---------------------------------------------------------
from matplotlib.patches import FancyBboxPatch
fig, ax = plt.subplots(figsize=(7.1, 1.95)); ax.set_xlim(-0.5, 100.5); ax.set_ylim(-2.8, 27); ax.axis('off')


def box(x, y, w, h, title, body, strong=False):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle='round,pad=0.3,rounding_size=0.8',
                                fc='#f6f5f2' if not strong else '#ffffff', ec=INK if strong else '#b9b4ae', lw=0.8))
    ax.text(x + 0.8, y + h - 1.2, title, fontsize=7, fontweight='bold', va='top', color=INK)
    ax.text(x + 0.8, y + h - 4.4, body, fontsize=6.1, va='top', color='#444444', linespacing=1.3)


def arrow(x0, y0, x1, y1, both=False):
    ax.annotate('', xy=(x1, y1), xytext=(x0, y0),
                arrowprops=dict(arrowstyle='<|-|>' if both else '-|>', color=INK, lw=0.8, mutation_scale=7))


box(0, 12.5, 18, 14, 'Evidence (exposed)', '16 discovery + 4 D\npractice starts: outcomes,\ntrajectories, failure labels\nF only: + 4 causal tables')
box(21.5, 12.5, 27, 14, 'Editor session (E or F)', 'GPT-6 Astra $\\leftrightarrow$ CPU kernel holding\nall weights; writes only 36 action\ntensors ($\\leq$65,536 entries, $\\|\\Delta\\|_2\\leq$53)\n$\\leq$12 turns, \\$10 warning', strong=True)
box(21.5, -2.3, 27, 11.3, 'Forward service (native sim)', '16 snapshot units: action chunks\n16 rollout units: paired episodes,\ncomplete per-case outcomes')
box(51.5, 12.5, 19, 14, 'Submission', 'hashed patch, accepted\nonly after a paired check\non $\\geq$4 practice states\n(or unchanged weights)')
box(73.5, 12.5, 26, 14, 'Frozen independent panel', '300 new starts, one flow seed\neach, shared by all endpoints\nstage 1: starts 0–99; pre-fixed\nWilson + exact McNemar vs A', strong=True)
box(73.5, -2.3, 26, 11.3, 'Comparison arms (no LLM)', 'A unedited; B random, norm-matched\nC bias calibration (demos)\nD gradient adaptation (demos)')
arrow(18.6, 19, 20.9, 19); arrow(49.1, 19, 50.9, 19); arrow(71.1, 19, 72.9, 19)
arrow(35, 9.6, 35, 12.0, both=True); arrow(86.5, 9.6, 86.5, 12.0)
ax.text(51.5, 4.5, 'Editors see practice starts only.\nHelper, validation, test and\npanel starts are never shown.', fontsize=6, color=MUTE, va='center', style='italic')
fig.savefig(HERE / 'workflow.pdf', bbox_inches='tight', pad_inches=0.02)
print('wrote panel.pdf footprint.pdf workflow.pdf')
