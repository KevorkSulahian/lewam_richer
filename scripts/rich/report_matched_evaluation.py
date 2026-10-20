"""Standalone scientific figures and the three-policy inference comparison."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import argparse
import json
import shutil
import subprocess
import sys
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from lewam.rich_supervision.provenance import atomic_json, file_sha256, utc_now

ARMS = ['frozen', 'ordinary', 'staged']
LABELS = ['Frozen', 'Ordinary fine-tuning', 'Supervised staged']
COLORS = ['#64748b', '#b45309', '#0369a1']
CATEGORIES = ['never_assembled', 'assembly_lost', 'hanging_incomplete']
CAT_LABELS = ['Frame never assembled', 'Assembly lost by end', 'Frame assembled; hanging incomplete']


def main():
    import modal
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run-id', default='matched-evaluation-20261020-v1')
    args = p.parse_args()
    exp = ROOT / 'experiments/rich_supervision'
    ev = exp / 'evidence/modal' / args.run_id / 'matched_evaluation'
    comp = json.loads((ev / 'comparison.json').read_text())
    assert comp['status'] == 'passed' and not comp['training'] and not comp['test_evaluated']
    volume = modal.Volume.from_name('lewam-rich-supervision-storage')
    viewer = ROOT.parent / 'artifacts/matched_evaluation_viewer'
    viewer.mkdir(parents=True, exist_ok=True)
    outcomes = {}
    for arm in ARMS:
        path = (exp / 'evidence/modal/full-replay-20261020-v1/full_replay/repeat_0/outcome.json'
                if arm == 'frozen' else ev / ('ordinary_thread4' if arm == 'ordinary' else arm) / 'outcome.json')
        outcomes[arm] = json.loads(path.read_text())
    flags = [comp['episode_successes'][arm] for arm in ARMS]
    rows = [{'index': i, 'episode': record['episode_id'], 'budget': 2 * record['goal_offset'],
             'flags': [f[i] for f in flags], 'executed': [comp['executed'][a][i] for a in ARMS],
             'categories': [comp['stages'][a]['records'][i]['failure_category'] for a in ARMS]}
            for i, record in enumerate(comp['episodes'])]
    scores = [comp['successes'][a] for a in ARMS]
    comparisons = comp['paired_vs_frozen']
    finding = '; '.join(f"{label}: {comparisons[a]['gained']} gained / {comparisons[a]['lost']} lost versus frozen"
                        for a, label in zip(ARMS[1:], LABELS[1:])) + ' on the same 20 familiar starts.'
    plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 11,
        'axes.spines.top': False, 'axes.spines.right': False})
    fig, (ax, matrix) = plt.subplots(1, 2, figsize=(12, 8.5), gridspec_kw={'width_ratios': [1, 1.15]})
    fig.subplots_adjust(top=.84, bottom=.15, left=.08, right=.98, wspace=.52)
    ax.bar(range(3), scores, width=.55, color=COLORS)
    for i, score in enumerate(scores): ax.text(i, score + .4, f'{score}/20 ({score * 5}%)', ha='center', fontsize=11)
    ax.set(title='Completed tasks', ylabel='Successful starts / 20', ylim=(0, 21.5),
           xticks=range(3), xticklabels=['Frozen', 'Ordinary', 'Supervised'], yticks=range(0, 21, 5))
    ax.grid(axis='y', alpha=.15); ax.set_axisbelow(True)
    pairs = '\n'.join(f"{label}: +{comparisons[a]['gained']} gained, −{comparisons[a]['lost']} lost"
                      for a, label in [('ordinary', 'Ordinary'), ('staged', 'Supervised')])
    ax.text(.02, .96, pairs, transform=ax.transAxes, fontsize=10, va='top')
    data = np.array(flags).T.astype(int)
    matrix.imshow(data, aspect='auto', cmap=ListedColormap(['#f1f5f9', '#0072b2']), vmin=0, vmax=1)
    matrix.set_xticks(range(3), ['Frozen', 'Ordinary', 'Supervised'])
    matrix.set_yticks(range(20), [f"{r['index']+1} · {r['episode']}" for r in rows], fontsize=8)
    matrix.set_title('Each shared start · S success / F failure', loc='left', fontsize=11)
    for i in range(20):
        for j in range(3): matrix.text(j, i, 'S' if data[i,j] else 'F', ha='center', va='center',
                                       color='white' if data[i,j] else '#475569', fontsize=9)
    fig.suptitle('The completed checkpoints on the verified evaluation setup', x=.06, ha='left', fontsize=18, fontweight='bold')
    fig.text(.06, .9, '20 familiar validation starts · same images, states, native budgets and policy seed · no new training', fontsize=10)
    fig.text(.06, .025, 'Frozen reference is the predeclared completed full replay (corroborated by an identical second replay).\nOne training seed and a small familiar set; no significance or unseen-generalization claim. Historical outcomes remain retained.', fontsize=9, color='#475569')
    result_path = exp / 'figures/matched_evaluation_results.png'
    fig.savefig(result_path, dpi=160); plt.close(fig)
    fig, axes = plt.subplots(1, 2, figsize=(13, 6.3))
    fig.subplots_adjust(top=.8, bottom=.27, left=.07, right=.98, wspace=.3)
    milestones = [('frame_grasp', 'Frame grasp'), ('assembled', 'Frame assembled'), ('tool_grasp', 'Tool grasp')]
    x = np.arange(4); width = .24
    for model, arm in enumerate(ARMS):
        records = comp['stages'][arm]['records']
        values = [sum(r['ever'][key] for r in records) for key, _ in milestones] + [comp['successes'][arm]]
        bars = axes[0].bar(x + (model-1)*width, values, width, color=COLORS[model], label=LABELS[model])
        axes[0].bar_label(bars, fontsize=9, padding=2)
    axes[0].set(xticks=x, xticklabels=[label for _, label in milestones] + ['Native success'],
        ylabel='Starts / 20', ylim=(0, 23), title='Milestones ever reached · not a sequential funnel')
    axes[0].tick_params(axis='x', labelsize=9); axes[0].legend(frameon=False, fontsize=9)
    left = np.zeros(3)
    for category, label, color, hatch in zip(CATEGORIES, CAT_LABELS,
            ['#b45309', '#d9b66f', '#0369a1'], ['', '//', '..']):
        values = [comp['failure_categories'][a][category] for a in ARMS]
        bars = axes[1].barh(range(3), values, left=left, color=color, hatch=hatch,
                           edgecolor='white', label=label)
        for i, value in enumerate(values):
            if value: axes[1].text(left[i]+value/2, i, str(value), ha='center', va='center', color='white' if category!='assembly_lost' else '#172033')
        left += values
    axes[1].set(yticks=range(3), yticklabels=LABELS, xlabel='Failed starts / 20',
                title='Failure stage at the end · reconstructed', xlim=(0, max(5, int(left.max())+1)))
    axes[1].invert_yaxis(); axes[1].legend(loc='upper left', bbox_to_anchor=(0, -.19), frameon=False, fontsize=9)
    fig.suptitle('Where the robot progresses and where it stops', x=.06, ha='left', fontsize=18, fontweight='bold')
    agreements = ' / '.join(str(comp['stages'][a]['terminal_success_agreement']) for a in ARMS)
    fig.text(.06, .87, f'Restored full-precision simulator states · native task outcomes remain authoritative · terminal agreement {agreements} of 20', fontsize=10)
    fig.text(.06, .025, 'Stage predicates are retrospective diagnostics. Physics forward recomputes contacts; grasp means bilateral finger contact, not guaranteed stable control.\n“Never assembled” is distinct from “assembled then lost.” A failure stage does not establish why the model failed.', fontsize=9, color='#475569')
    stages_path = exp / 'figures/matched_evaluation_stages.png'
    fig.savefig(stages_path, dpi=160); plt.close(fig)
    def retrieve_video(item):
        model, index = item; arm = ARMS[model]; outcome = outcomes[arm]; name = f'env_{index}.mp4'
        expected = outcome['video_manifest'][name]['sha256']
        original = viewer / f'videos/{model}/{name}'; original.parent.mkdir(parents=True, exist_ok=True)
        remote = str(Path(outcome['native_video_dir']) / name).removeprefix('/vol/lewam')
        if not original.exists():
            previous = ROOT.parent / 'artifacts/full_replay_viewer/videos/0' / name
            if arm == 'frozen' and previous.exists() and file_sha256(previous) == expected: shutil.copyfile(previous, original)
            else: original.write_bytes(b''.join(volume.read_file(remote)))
        assert file_sha256(original) == expected
        crop = viewer / f'agent/{model}/{name}'; crop.parent.mkdir(parents=True, exist_ok=True)
        executed = comp['executed'][arm][index]
        def frame_count(path):
            data = json.loads(subprocess.check_output(['ffprobe','-v','error','-select_streams','v:0',
                '-show_entries','stream=nb_frames','-of','json',str(path)],text=True))
            return int(data['streams'][0]['nb_frames'])
        native_frames = frame_count(original)
        assert native_frames == comp['world_steps'][arm] and executed <= native_frames
        if not crop.exists() or frame_count(crop) != executed: subprocess.run(['ffmpeg', '-v', 'error', '-y', '-i', str(original),
            '-vf', 'crop=224:224:16:16', '-an', '-c:v', 'libx264', '-crf', '22', '-preset', 'veryfast',
            '-threads', '1', '-frames:v', str(executed), '-movflags', '+faststart', str(crop)], check=True)
        assert frame_count(crop) == executed
        return f'{model}/{index}', {'native_volume_path': remote, 'native_sha256': expected,
            'agent_sha256': file_sha256(crop), 'crop_xywh': [16,16,224,224],
            'native_frames': native_frames, 'agent_frames': executed,
            'trim': 'First N post-action frames where N is the validated executed-action count; removes native batch idle tail.'}
    with ThreadPoolExecutor(4) as pool:
        videos = dict(pool.map(retrieve_video, [(m,i) for m in range(3) for i in range(20)]))
    failed_frozen = [r['index'] for r in rows if not r['flags'][0]]
    frozen_sheet = exp / 'figures/matched_frozen_failures.png'
    fig, axes = plt.subplots(len(failed_frozen), 3, figsize=(10, 3 * len(failed_frozen)), squeeze=False)
    fig.subplots_adjust(top=.91, bottom=.045, hspace=.4, wspace=.08)
    for row_index, index in enumerate(failed_frozen):
        clip = viewer / f'agent/0/env_{index}.mp4'
        duration = float(subprocess.check_output(['ffprobe','-v','error','-show_entries','format=duration',
            '-of','default=noprint_wrappers=1:nokey=1',str(clip)], text=True).strip())
        for column, second in enumerate([0, duration/2, max(0,duration-.15)]):
            pixels = subprocess.check_output(['ffmpeg','-v','error','-ss',str(second),'-i',str(clip),
                '-frames:v','1','-f','rawvideo','-pix_fmt','rgb24','pipe:1'])
            ax = axes[row_index,column]; ax.imshow(np.frombuffer(pixels,np.uint8).reshape(224,224,3))
            ax.set_axis_off(); ax.set_title(f"{['Beginning','Middle','End'][column]} · {second:.1f}s", fontsize=10)
        axes[row_index,0].text(-.08,.5,f"Start {index+1}\n{rows[index]['episode']}",transform=axes[row_index,0].transAxes,
            ha='right',va='center',fontsize=9)
    fig.suptitle('Every frozen-policy failure · recorded agent camera', fontsize=16, fontweight='bold')
    fig.text(.05,.02,'All four failures, not a selected subset. Frames sample the beginning, middle and end of each complete recording.',fontsize=9)
    fig.savefig(frozen_sheet,dpi=145,bbox_inches='tight');plt.close(fig)
    # Explicitly diagnostic, outcome-selected examples; all 60 videos remain accessible.
    selected = []
    for predicate in [lambda r: not r['flags'][0] and r['flags'][2],
                      lambda r: r['flags'][0] and not r['flags'][2],
                      lambda r: not any(r['flags'])]:
        row = next((r for r in rows if predicate(r) and r['index'] not in selected), None)
        if row is not None: selected.append(row['index'])
    if not selected: selected = [next((r['index'] for r in rows if len(set(r['flags']))>1), 0)]
    gifs = []
    for index in selected:
        path = exp / f'figures/matched_inference_start_{index}.gif'
        command = ['ffmpeg', '-v', 'error', '-y']
        for model in range(3): command += ['-i', str(viewer / f'agent/{model}/env_{index}.mp4')]
        duration = max(float(subprocess.check_output(['ffprobe','-v','error','-show_entries','format=duration','-of','default=noprint_wrappers=1:nokey=1',str(viewer / f'agent/{m}/env_{index}.mp4')], text=True).strip()) for m in range(3)) / 8
        filters = []
        for model, label in enumerate(['Frozen', 'Ordinary', 'Supervised']):
            label += ' | ' + ('success' if flags[model][index] else 'failure')
            filters.append(f"[{model}:v]setpts=PTS/8,tpad=stop_mode=clone:stop_duration=120,trim=duration={duration},fps=3,scale=160:160,pad=160:184:0:24:color=white,drawtext=text='{label}':x=4:y=5:fontsize=11:fontcolor=black[v{model}]")
        filters.append('[v0][v1][v2]hstack=inputs=3:shortest=1,split[a][b];[a]palettegen=max_colors=64[p];[b][p]paletteuse=dither=bayer')
        subprocess.run(command + ['-filter_complex', ';'.join(filters), str(path)], check=True); gifs.append(path)
    payload = {'models': LABELS, 'scores': scores, 'finding': finding, 'rows': rows,
               'videos': videos, 'paired': comparisons}
    atomic_json(viewer / 'data.json', payload)
    (viewer / 'data.js').write_text('window.MATCHED_DATA=' + json.dumps(payload) + ';\n')
    shutil.copyfile(ROOT / 'scripts/rich/matched_evaluation_viewer.html', viewer / 'index.html')
    table = '\n'.join(f"| {label} | {comp['successes'][a]}/20 ({comp['successes'][a]*5}%) | " +
                     ('Reference' if a == 'frozen' else f"+{comparisons[a]['gained']} gained / −{comparisons[a]['lost']} lost") + ' |'
                     for a, label in zip(ARMS, LABELS))
    stage_table = '\n'.join(f"| {label} | " + ' | '.join(str(comp['failure_categories'][a][key]) for key in CATEGORIES) + ' |'
                           for a, label in zip(ARMS, LABELS))
    costs = [json.loads(path.read_text()) for path in sorted(ev.glob('compute_*.json'))]
    total = sum(c['estimated_usd'] for c in costs)
    atomic_json(ev / 'total_compute_estimate.json', {'kind': 'requested_function_resource_proxy_not_invoice',
        'estimated_usd': total, 'calls': costs})
    best = max(comp['successes'][a] for a in ARMS[1:])
    conclusion = ('Neither trained checkpoint beats frozen on this fixed comparison.' if best <= scores[0] else
                  'A trained checkpoint exceeds frozen in this fixed comparison; replication is still needed.')
    control = comp['ordinary_thread_control_numeric']
    control_equal = all(control[key]['executed']['equal'] and control[key]['lengths_equal']
        and control[key]['execution_masks_equal_on_shared_steps'] for key in ['actions','post_states'])
    control_note = (f"Every executed action and post-action state matched exactly across the two ordinary controls over {control['actions']['shared_steps']:,} global steps."
                    if control_equal else 'The two ordinary-control numeric traces differ; their complete comparison remains preserved.')
    previews = '\n\n'.join(f'**Start {i+1} · {rows[i]["episode"]}**\n\n![Actual inference]({path.relative_to(exp)})'
                             for i, path in zip(selected, gifs))
    report = f'''# Completed checkpoints: matched evaluation and failure stages

**{conclusion}** {finding}
The supervised checkpoint rescues **{comparisons['staged']['gained']}** frozen failures
and loses **{comparisons['staged']['lost']}** frozen successes in this comparison.
The supervised checkpoint is unchanged from its earlier 12/20 evaluation: a different
replay score is evaluation variation, not a new training improvement.

| Policy | Native complete-task success | Paired change against frozen |
|---|---:|---|
{table}

![Measured outcomes on all twenty starts](figures/matched_evaluation_results.png)

## What this comparison establishes

The primary comparison uses the already completed ordinary and supervised staged final
epoch-5 checkpoints. All three originate from our completed 13-hour P training run.
No new training occurred. Frozen is predeclared repeat 0 of
the [completed full replay](FULL_REPLAY_REPORT.md), which scored 16/20 in each of
two distinct-GPU runs with byte-identical traces. It is reused once as the reference,
not selected or pooled after inspecting these results.

The ordinary rollout passed before the separate offline stage analysis hit its
150-second cap. That failed invocation is retained. A recorded repair reused its
saved trajectory and the frozen trajectory. The first analysis-only repair was
cancelled after identifying repeated NPZ-member decompression; its partial evidence
and a conservative wall-time cost proxy are retained. The successful reader builds
one simulator and materializes the post-state array once per analysis process,
then submits only the unfinished supervised evaluation. That analysis recovery
did not rerun the ordinary rollout. Repair compute is included below.

**Thread-setting control:** the initial ordinary invocation used 8 Torch inter-op
threads, versus 4 in the reference and supervised run. Its valid 11/20 result and
all evidence remain preserved, but it is not used in the primary matched comparison.
One separately predeclared ordinary control pins inter-op threads to 4 before model
initialization, then evaluates the same checkpoint/start allowlist. This control is
chosen for settings compliance, before its outcome is known; no score-based selection.
The historical source of score variation is still unresolved, and this does not
establish a causal effect of thread count.

The original thread-8 versus controlled thread-4 action and post-state comparison
is preserved in `ordinary_thread_control_numeric` in comparison.json. This describes
one checkpoint and two fresh runtime contexts; it does not establish general
thread invariance or explain the earlier frozen/supervised score discrepancies.
**{control_note}**

All twenty starts, initial images/states/controllers/hidden numeric arrays, native
budgets, flow seed 70007, dependency versions and backend/thread settings match the
reference. Upstream evaluator, policy and simulator wrappers remain byte-identical.
The tracing sidecar now selects the explicit checkpoint from a fixed SHA allowlist;
it makes no policy-action or RNG-protocol change. Full source/checkpoint/trace hashes
are retained in [comparison evidence]({ev.relative_to(exp)}/comparison.json).

The native batched evaluator shares policy-generator state across active starts:
different success times can change subsequent random-draw assignment. This matches
the original benchmark; a matched seed does not guarantee identical per-start flow
draws across policies. Instrumentation adds read/copy overhead. The reference was
run previously, not concurrently with the new evaluations.

## Where failures happen

![Reconstructed task milestones and failure stages](figures/matched_evaluation_stages.png)

| Policy | Frame never assembled | Assembly reached, lost by end | Assembled at end, hanging incomplete |
|---|---:|---:|---:|
{stage_table}

These categories are exclusive among native failures. Assembly-ever and assembly-at-end
are distinct. Grasp is a bilateral finger-contact proxy. Task phases come from
restoring every actually executed post-action state in a separate simulator process,
without taking actions. Restored initial RGB matches are
{' / '.join(str(comp['stages'][a]['initial_rgb_matches']) for a in ARMS)} of 20;
reconstructed terminal success agrees with native flags on
{' / '.join(str(comp['stages'][a]['terminal_success_agreement']) for a in ARMS)} of 20
(frozen / ordinary / supervised). Full per-start stage records are retained.
`sim.forward()` recomputes contacts, which can differ from live-step cached contacts;
native task flags control success throughout. Stage observations locate incomplete
behavior and do not prove that missing labels caused it.

The supervised replay reaches frame assembly on
**{sum(r['ever']['assembled'] for r in comp['stages']['staged']['records'])}/20** starts,
versus **{sum(r['ever']['assembled'] for r in comp['stages']['frozen']['records'])}/20**
for frozen. That stage count is separate from complete-task success: improved
assembly coverage can coexist with incomplete hanging and lost successes elsewhere.

## Watch the actual inference

[Open all sixty recordings](http://127.0.0.1:4178/) with three-policy playback,
start selection, outcome filters, seeking and speed controls. They represent twenty
unique familiar situations. The GIFs below are explicitly selected diagnostic examples:
first supervised gain, first supervised loss and first all-policy failure in manifest order, when present.
They are not representative performance samples. Playback is accelerated 8× and
holds shorter recordings on their last frame so longer failures remain visible. All full videos remain in the viewer.
Native panel recordings include an inactive tail after a start terminates while
other batch members continue. Derived agent-camera clips stop after that start's
validated executed-action count; all 60 frame counts are checked independently with
ffprobe. Frame zero follows action zero. Original batch recordings remain unchanged.

{previews}

## The frozen policy's remaining bottleneck

All four native frozen-policy failures showed bilateral finger contact with the
frame at some point, but none reached the simulator's frame-assembly predicate.
Contact is a grasp proxy, not proof of a stable grasp. This focuses the next
investigation on grasp stability and frame-to-stand positioning/orientation during
insertion. It does not show that extra labels would necessarily fix the behavior.

![Every frozen-policy failure, beginning to end](figures/matched_frozen_failures.png)

The supervised policy's gains and losses make preserving successful behavior an
immediate research target. Before more training, a separately bounded replay of
this supervised checkpoint in the verified harness would check whether its current
score repeats: the historical 12/20 versus current score is still unexplained.
A subsequent proposed pilot would constrain policy changes toward the frozen
model's actions while retaining useful supervision. Frame-tip/stand relative pose
and grasp stability are possible task-specific targets after the behavior-preserving
control is established. Simulator signals would be training-only; inference would
still use images. These are hypotheses, not implemented or launched runs.
Require a reproducible validation gain with acceptable lost-success counts before scaling up.

## Historical results and limits

The prior staged study remains **13/20 frozen, 11/20 ordinary, 12/20 supervised**.
Changed outcome indices for every policy are recorded in comparison.json. The cause
of the historical frozen discrepancy remains unresolved; no old score was replaced
and no valid failure was retried to obtain a better result.
The supervised checkpoint's historical score also differs from the current replay.
The identical frozen reference replay does not establish repeatability for every
fine-tuned checkpoint. No additional supervised replay has been launched here.
Against the corresponding historical staged-study recordings, current exact MP4
matches are {' / '.join(str(comp['historical_staged_study'][a]['byte_identical_native_videos']) for a in ARMS)}
of 20 (frozen / ordinary / supervised). Video equality is distinct from full-precision
numeric-trace equality; historical fine-tuned action/state traces were not captured.

Only one additional-training seed and twenty familiar validation starts are available.
The P source checkpoint already saw the demonstration pool before these fine-tuning
splits. These measurements do not establish unseen-data generalization, statistical
significance, or a general method ranking. The sealed fifty-start test stays untouched.
The staged recipe changes trainability, learning rates and update counts as well as
supervision; its comparison does not isolate the causal effect of labels.

## Persistent evidence

- [Declared scope](MATCHED_EVALUATION_RUN.md), [all measurements]({ev.relative_to(exp)}/comparison.json),
  [executed source manifest]({ev.parent.relative_to(exp)}/source_manifest.json).
- All 60 primary native videos are SHA-verified. Traces and replan streams are SHA-verified;
  the frozen files are reused unchanged. There are 60 new rollouts: 40 in the primary
  matched comparison and 20 in the retained original ordinary thread-8 run.
- Volume `lewam-rich-supervision-storage`: raw results
  `/results/rich_supervision/modal/{args.run_id}/matched_evaluation/`;
  frozen traces remain under `/results/rich_supervision/modal/full-replay-20261020-v1/full_replay/repeat_0/`.
- Report and viewer persistent prefix `/artifacts/matched_evaluation/{args.run_id}/`;
  local viewer `{viewer}`. Raw datasets, checkpoints, MP4s and full binary traces stay outside Git.
- New-call compute proxy **${total:.3f}**, not an invoice; excludes image startup/build,
  storage and egress. No RLM resources or ledgers were modified.

Task-relevant supervision, any new training, multi-seed replication and final-study
evaluation remain future work requiring a separately declared milestone.
'''
    report_path = exp / 'MATCHED_EVALUATION_REPORT.md'; report_path.write_text(report)
    figures = [result_path, stages_path, frozen_sheet, *gifs]
    build = {'status': 'passed', 'created_at': utc_now(), 'run_id': args.run_id,
        'video_count': 60, 'new_rollouts': 60, 'primary_new_rollouts': 40, 'unique_starts': 20, 'successes': scores,
        'videos': videos, 'selected_preview_indices': selected,
        'preview_selection': 'First supervised gain, first supervised loss and first all-policy failure in manifest order when present; diagnostic outcome-selected examples.',
        'report_sha256': file_sha256(report_path), 'renderer_sha256': file_sha256(Path(__file__)),
        'comparison_sha256': file_sha256(ev / 'comparison.json'),
        'figure_sha256': {path.name: file_sha256(path) for path in figures},
        'viewer_hashes': {name: file_sha256(viewer / name) for name in ['index.html', 'data.js', 'data.json']},
        'training': False, 'test_evaluated': False}
    atomic_json(viewer / 'manifest.json', build); atomic_json(ev / 'report_build.json', build)
    print(json.dumps({'report': str(report_path), 'successes': scores, 'previews': selected, 'cost_proxy_usd': total}, indent=2))


if __name__ == '__main__': main()
