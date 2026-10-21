"""Standalone scientific figures, recorded expert comparisons and evidence narrative."""
from pathlib import Path
import json
import shutil
import sys
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
ROOT = Path(__file__).resolve().parents[2]; sys.path.insert(0, str(ROOT))
from lewam.rich_supervision.recovery import RUN_ID
from lewam.rich_supervision.provenance import atomic_json, file_sha256
from scripts.rich.report_coverage import inference_gif
from scripts.rich.report_improvements import frame_count


def main():
    exp = ROOT/'experiments/rich_supervision'; ev = exp/'evidence/modal'/RUN_ID/'recovery'
    comp = json.loads((ev/'comparison.json').read_text()); assert comp['status'] == 'passed'
    audit = json.loads((ev/'audit_v3/summary.json').read_text())
    colors = ['#42657e', '#c47a20']; figures = []
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':11,'axes.spines.top':False,'axes.spines.right':False})
    def save(fig, name):
        path = exp/'figures'/f'recovery_{name}.png'; fig.savefig(path, dpi=160); plt.close(fig); figures.append(path)
    categories = [('frame_not_inserted', 'Frame not inserted'), ('hanging_incomplete', 'Tool not hanging'), ('never_tool_grasp', 'Tool never grasped')]
    fig, ax = plt.subplots(figsize=(10, 5)); fig.subplots_adjust(left=.25, right=.95, top=.8, bottom=.21)
    y = np.arange(len(categories))
    for j, seed in enumerate(['70007', '170007']):
        values = [audit['seeds'][seed]['counts'][key] for key, _ in categories]
        bars = ax.barh(y+(j-.5)*.36, values, .32, color=colors[j], label=f'Noise seed {seed}'); ax.bar_label(bars, padding=4)
    ax.set_yticks(y, [label for _, label in categories]); ax.invert_yaxis(); ax.set_xlim(0, 6)
    ax.set_xlabel('Failed recorded attempts'); ax.legend(frameon=False); ax.grid(axis='x', alpha=.15); ax.set_axisbelow(True)
    fig.suptitle('Where the frozen policy failed · measured', fontsize=17)
    fig.text(.04, .04, '16 failures among 60 existing recordings; 30 familiar starts reused at two noise seeds.\nGrasp and placement stages are reconstructed proxies. No new learned-policy rollout or training.', fontsize=10)
    save(fig, 'failure_stages')
    definitions = [('expert', 'raw', 'Recorded actions'), ('expert', 'tracking', 'Hand-path tracking'),
                   ('expert_repair', 'object', 'Object v1 · guard bug'), ('expert_release', 'object', 'Object v2 · release fix')]
    groups = []; methods = []
    for stage, method, name in definitions:
        records = [r for r in comp['expert_results'][stage]['records'] if r['method'] == method]
        counts = [sum(r['native_success'] for r in records if r['perturbed'] == disturbed) for disturbed in [False, True]]
        eligible = sum(r['native_success'] and r['control_success'] and r['perturbed'] and r['disturbance_eef_displacement_m'] >= .005 for r in records)
        groups.append({'name': name, 'counts': counts, 'eligible': eligible})
        for disturbed in [False, True]: methods.append({'name':name+(' · disturbed' if disturbed else ' · control'), 'stage':stage,'method':method,'disturbed':disturbed,'successes':counts[int(disturbed)]})
    fig, ax = plt.subplots(figsize=(11, 6)); fig.subplots_adjust(left=.28, right=.91, top=.82, bottom=.23)
    y = np.arange(4)
    for j, label in enumerate(['Undisturbed control', 'Disturbed attempt']):
        bars = ax.barh(y+(j-.5)*.36, [g['counts'][j] for g in groups], .32, color=colors[j], label=label); ax.bar_label(bars, padding=4)
    ax.set_yticks(y, [g['name'] for g in groups]); ax.invert_yaxis(); ax.set_xlim(0, 8.7); ax.set_xticks(range(9)); ax.set_xlabel('Successful attempts / eight training demonstrations'); ax.legend(frameon=False)
    ax.grid(axis='x', alpha=.15); ax.set_axisbelow(True); fig.suptitle('Recovery expert feasibility · measured', fontsize=17)
    fig.text(.04, .04, 'Success requires three consecutive native flags. Eight demonstrations are reused in each case.\nExpert versions use privileged simulator state; these are engineering checks, not trained-model performance.\nA usable correction also needs a successful matching control and at least 5mm disturbance.', fontsize=9)
    save(fig, 'expert_checks')
    gate = comp['expert_results']['expert_release']['gate']; eligible = len(gate['successful_training_demos'])
    finding = f'The corrected expert qualifies on {eligible}/8 training demonstrations; the minimum is four.'
    finding += ' The gate passed; recovery data and matched training remain separate dependent stages.' if gate['passed'] else ' The gate failed. Recovery-data collection and model fine-tuning were not started.'
    viewer = ROOT.parent/'artifacts/recovery_viewer'; viewer.mkdir(parents=True, exist_ok=True)
    episodes = sorted({r['episode_id'] for r in comp['expert_results']['expert']['records']}); rows = []
    video_manifest = {}
    for episode in episodes:
        attempts = []
        for m in methods:
            record = next(r for r in comp['expert_results'][m['stage']]['records'] if r['episode_id'] == episode and r['method'] == m['method'] and r['perturbed'] == m['disturbed'])
            key = f"{m['stage']}/{record['label']}"; source = Path(comp['verified_videos'][key]['local'])
            assert file_sha256(source) == record['video_sha256'] and frame_count(source) > 1
            name = f"clips/{m['stage']}/{record['label']}.mp4"; target = viewer/name; target.parent.mkdir(parents=True, exist_ok=True); shutil.copyfile(source, target)
            video_manifest[name] = {'sha256': file_sha256(target), 'volume_source': comp['verified_videos'][key]['volume'], 'frames': frame_count(target)}
            attempts.append({'video':name,'success':record['native_success'],'steps':record['steps'],'source_sha256':record['video_sha256']})
        rows.append({'episode':episode,'attempts':attempts})
    data = {'methods': methods, 'rows': rows, 'finding': finding}
    atomic_json(viewer/'data.json', data); (viewer/'data.js').write_text('window.RECOVERY_DATA = '+json.dumps(data)+';\n')
    shutil.copyfile(ROOT/'scripts/rich/recovery_viewer.html', viewer/'index.html')
    atomic_json(viewer/'manifest.json', {'status':'passed','videos':video_manifest,'comparison_sha256':file_sha256(ev/'comparison.json')})
    left = viewer/rows[0]['attempts'][3]['video']; right = viewer/rows[0]['attempts'][7]['video']
    gif = exp/'figures/recovery_expert_first_demo.gif'
    inference_gif(left, right, gif, 'Hand tracking · disturbed', 'Object v2 · disturbed'); figures.append(gif)
    table = '\n'.join(f"| {g['name']} | {g['counts'][0]}/8 | {g['counts'][1]}/8 | {g['eligible']}/8 |" for g in groups)
    body = f'''# Recovery data: diagnosis and expert feasibility

**Measured result:** {finding}

The learned model has not changed. Frozen P remains our reference. The work here
checks whether an automated expert can supply trustworthy corrective action examples.

![Existing frozen-policy failure stages](figures/recovery_failure_stages.png)

Of sixteen failed recordings, **nine never insert the frame, six fail to hang the
tool, and one never grasps the tool**. No failure is classified as never grasping
the frame or losing an already assembled frame. The sixty recordings reuse thirty
familiar starts at two noise seeds; the original P model saw this pool during
pretraining. Native success remains authoritative. Source: the
[verified audit](evidence/modal/{RUN_ID}/recovery/audit_v3/summary.json).

![Measured expert checks](figures/recovery_expert_checks.png)

| Expert version | Undisturbed control | Disturbed attempt | Eligible paired recoveries |
|---|---:|---:|---:|
{table}

The corrected controller completes {groups[-1]['counts'][1]} disturbed attempts,
but only {eligible} also has a successful undisturbed control. Those successful
attempts are retained; the automated generator has not passed this pilot's
predeclared reliability gate. **Recovery training remains untested.** This result
does not establish that learning from good recovery examples would fail.

Each case reuses the same eight training demonstrations and source segment starts.
The disturbance is four executed bounded actions, not a teleported object. No
live state reset occurs after an attempt begins. Corrective examples must finish
the full task for three consecutive native observations, have a successful same-
expert control, displace the hand by at least 5mm and respect finite [-1,1] action
bounds. A success during the disturbance cannot qualify. The gate requires four
distinct training demonstrations and was not lowered after seeing outcomes.

The initial hand-path tracker qualifies on two demonstrations. Object v1 retained
an invalid wait-for-assembly-before-release guard. All eight source demonstrations
end finger contact before assembly completes. Object v2 fixes this ordering using
the recorded placement pose, retaining the same IDs, disturbances and quality gate.
Every control, failed attempt and intermediate version remains available. These
are disturbed demonstration continuations, not actual learner-visited failure
states; expert success cannot establish an improvement of the learned policy.

## Recorded attempts

The [local paired player](http://127.0.0.1:4183/) contains all **64 attempts** across
eight training demonstrations and eight method/control combinations. Select any
demonstration and controller. Videos record every fourth action at 5fps, with
extra success/final frames; different versions follow the reference at different
speeds. Playback aligns elapsed recording time rather than semantic stage.

The example below uses the first training demonstration in the fixed source order,
not the best-scoring outcome. Left: original hand tracker; right: corrected object
tracker, both disturbed. Playback is 4×; shorter recordings hold their final frame.

![First-source expert comparison](figures/recovery_expert_first_demo.gif)

## Verification and limitations

The audit repair passes **60/60 exact initial images and 60/60 native terminal
flags**. A complete 469-action stored replay reproduced every packed state exactly.
A normal forward refresh changed a terminal flag at unchanged packed coordinates.
The verified Euler reconstruction recovered the live cached geometry within
4.44e-16 and identical contact pairs. This is explained by geometry being cached
before the last 2ms position integration in the
[MuJoCo 3.8.1 source](https://github.com/google-deepmind/mujoco/blob/3.8.1/src/engine/engine_forward.c).
No live evaluator, historical score or threshold was changed. The second stored
action replay diverged by 1.11e-16 at step zero and remains a failed diagnostic;
historical native evaluation variation is still unresolved.

The benchmark's robosuite-1.4.1 metadata versus the pinned 1.5.1 runtime remains a
limitation for replaying recorded demonstration actions. Expert feedback uses
privileged simulator state only to generate data; it is not available to the
deployed image-only policy. All expert episodes are in the training partition;
validation failures guide diagnosis but supply no training corrections. No test
trajectory was opened for labels or evaluated. No new learned-policy result is
claimed by these engineering checks.

Independent verification reads actual state/action/flag arrays and original
videos, checks successful controls, temporal continuity, action bounds, hashes,
episode membership and gate calculations. Canonical expert tests passed without
skips. See the [comparison receipt](evidence/modal/{RUN_ID}/recovery/comparison.json),
[run contract](RECOVERY_RUN.md), and [artifact/shutdown receipt](evidence/modal/{RUN_ID}/recovery/artifact_verification.json).

Requested-function resource proxy: **${comp['requested_function_resource_proxy_usd_not_invoice']:.3f}**,
not an invoice; build/startup/storage/egress excluded. Raw traces and videos persist
on Modal Volume `lewam-rich-supervision-storage` under
`/results/rich_supervision/modal/{RUN_ID}/recovery/`. Source snapshots and failed
checks are preserved; RLM resources are unchanged.
'''
    (exp/'RECOVERY_REPORT.md').write_text(body)
    atomic_json(ev/'report_build.json', {'status':'passed','renderer_sha256':file_sha256(Path(__file__)),
        'comparison_sha256':file_sha256(ev/'comparison.json'),'report_sha256':file_sha256(exp/'RECOVERY_REPORT.md'),
        'figure_sha256':{p.name:file_sha256(p) for p in figures},'viewer':str(viewer),
        'viewer_sha256':{name:file_sha256(viewer/name) for name in ['index.html','data.json','data.js','manifest.json']}})
    print(json.dumps({'status':'passed','viewer':str(viewer),'expert_gate':gate}))


if __name__ == '__main__': main()
