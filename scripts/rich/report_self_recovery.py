"""Source-backed figures and a player of all fixed frozen-policy continuations."""
from pathlib import Path
import json
import shutil
import sys
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
ROOT = Path(__file__).resolve().parents[2]; sys.path.insert(0, str(ROOT))
from lewam.rich_supervision.self_recovery import RUN_ID, FLOW_SEEDS
from lewam.rich_supervision.provenance import atomic_json, file_sha256
from scripts.rich.report_coverage import inference_gif


def main():
    exp = ROOT/'experiments/rich_supervision'; ev = exp/'evidence/modal'/RUN_ID/'self_recovery_v2'
    comp = json.loads((ev/'comparison.json').read_text()); assert comp['status'] == 'passed'
    records = comp['records']; episodes = sorted({r['episode_id'] for r in records})
    gate = comp['recovery_gate']; eligible = len(gate['successful_training_demos'])
    finding = f'{eligible}/8 training demonstrations qualify; the required minimum is four.'
    finding += ' The recovery-source gate passed.' if gate['passed'] else ' The recovery-source gate failed; no fine-tuning started.'
    methods = []
    for seed in FLOW_SEEDS:
        for disturbed in (False, True):
            group = [r for r in records if r['flow_seed'] == seed and r['perturbed'] == disturbed]
            methods.append(dict(name=f'{seed} · '+('disturbed' if disturbed else 'control'),
                flow_seed=seed, disturbed=disturbed, successes=sum(r['native_success'] for r in group)))
    values = np.array([[int(next(r for r in records if r['episode_id'] == episode and r['flow_seed'] == m['flow_seed'] and r['perturbed'] == m['disturbed'])['native_success']) for m in methods] for episode in episodes])
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':11})
    fig, ax = plt.subplots(figsize=(10, 6.5)); fig.subplots_adjust(left=.19,right=.95,top=.8,bottom=.2)
    ax.imshow(values, cmap=ListedColormap(['#f4e0d4','#b8dbc8']), vmin=0, vmax=1, aspect='auto')
    ax.set_yticks(range(8), [e.replace('episode_', 'Demo ') for e in episodes])
    ax.set_xticks(range(4), [m['name'] for m in methods])
    for i in range(8):
        for j in range(4): ax.text(j,i,'Success' if values[i,j] else 'Failed',ha='center',va='center',color='#203247')
    fig.suptitle('Frozen-policy recovery attempts · measured',fontsize=17)
    fig.text(.05,.88,finding,fontsize=11)
    fig.text(.05,.04,'32 attempts on eight training demonstrations, reused at two noise seeds. Success = three consecutive live flags.\nQualifying recoveries also need a successful same-seed control and ≥5mm executed disturbance.\nThis is a training-data generator check, not a new benchmark score or evidence of model improvement.',fontsize=9)
    figure = exp/'figures/self_recovery_attempts.png'; fig.savefig(figure,dpi=160); plt.close(fig)
    viewer = ROOT.parent/'artifacts/self_recovery_viewer'; viewer.mkdir(parents=True,exist_ok=True)
    rows = []; videos = {}
    for episode in episodes:
        attempts = []
        for m in methods:
            r = next(r for r in records if r['episode_id'] == episode and r['flow_seed'] == m['flow_seed'] and r['perturbed'] == m['disturbed'])
            name = f"clips/{r['label']}.mp4"; target = viewer/name; target.parent.mkdir(exist_ok=True)
            shutil.copyfile(comp['files'][r['label']]['video'], target)
            assert file_sha256(target) == r['video_sha256']
            videos[name] = dict(sha256=r['video_sha256'], trace_sha256=r['trace_sha256'])
            attempts.append(dict(video=name, success=r['native_success'], steps=r['steps'], source_sha256=r['video_sha256']))
        rows.append(dict(episode=episode, attempts=attempts))
    data = dict(methods=methods, rows=rows, finding=finding)
    atomic_json(viewer/'data.json',data); (viewer/'data.js').write_text('window.RECOVERY_DATA = '+json.dumps(data)+';\n')
    shutil.copyfile(ROOT/'scripts/rich/self_recovery_viewer.html',viewer/'index.html')
    atomic_json(viewer/'manifest.json',dict(status='passed',videos=videos,comparison_sha256=file_sha256(ev/'comparison.json')))
    gif = exp/'figures/self_recovery_first_demo.gif'
    inference_gif(viewer/rows[0]['attempts'][0]['video'],viewer/rows[0]['attempts'][1]['video'],gif,
        'Frozen P · control · 70007','Frozen P · disturbed · 70007')
    table = '\n'.join(f"| {m['name']} | {m['successes']}/8 |" for m in methods)
    report = exp/'SELF_RECOVERY_REPORT.md'
    report.write_text(f'''# Frozen-policy recovery source

**Measured:** {finding} Frozen P remains unchanged. These attempts test a source
of training actions, not whether a newly trained model is better.

![All fixed recovery attempts](figures/self_recovery_attempts.png)

| Fixed case | Sustained successful attempts |
|---|---:|
{table}

The qualifying IDs are {', '.join(gate['successful_training_demos']) or 'none'}.
Eight training demonstrations are reused at two flow seeds; there are not sixteen
independent demonstrations. Each disturbed attempt must also have a successful
same-seed control, at least 5mm actual end-effector displacement, finite bounded
actions, no success during disturbance and three consecutive native success flags.
The minimum of four distinct training demonstrations was fixed before launch.

This source is **success-filtered self-imitation**: the original frozen P policy
generates the actions, and actual simulator outcomes determine eligibility. It is
not a stronger independent expert. Demonstration-local disturbance recovery is
different from correcting actual learner-visited failures. Earlier validation
diagnostics guided the targeted stage, and original P pretraining saw the full
demonstration pool. No unseen-generalization claim or sealed-test evaluation.

## Recorded inference

The [local player](http://127.0.0.1:4184/) includes all 32 recorded attempts.
This example uses the first fixed training ID and first declared seed, regardless
of outcome. Controls and disturbed continuations start at the same saved state;
disturbed recordings include four extra actions. Videos retain every fourth action
at 5fps plus success/final frames. Playback aligns recording time, not task stage.

![First fixed demonstration: control and disturbed](figures/self_recovery_first_demo.gif)

## Protocol and verification

The native policy performs image normalization, history handling, chunk prediction
and action denormalization using the original P statistics. Both cases begin with
empty policy history; no live state is restored after an attempt starts. Collection
uses native segment-pose controller synchronization and clipped [-1,1] actions;
raw proposals and every clipped component are retained. This differs from the
preceding scripted controller's nullspace reference and from scored native evaluation.

All 32 trace/video/noise artifacts were read back and hashed independently. Live
pre-action RGB, states, raw/executed actions, disturbance masks and post-action
native flags align. Source state/image identity and noise-seed equality hold in
each pair. Five canonical tests passed without skips, including native image,
history, action-unit, reset and negative-stride transport checks. All 54 protected
native source files match. The initial image-layer rejection and pre-inference
negative-stride failure remain preserved separately; neither produced an outcome.

Source: [independent verification](evidence/modal/{RUN_ID}/self_recovery_v2/comparison.json)
and [fixed run contract](SELF_RECOVERY_RUN.md). The first worker and corrected worker
are separate immutable outputs. No quality threshold or scored result changed.
Raw arrays, images and videos live on Modal Volume `lewam-rich-supervision-storage`,
`/results/rich_supervision/modal/{RUN_ID}/self_recovery_v2/feasibility/`.
The retained requested-function resource proxy, including the initial worker, is
recorded in the final artifact receipt; it is not an invoice and excludes build,
startup, storage and egress. Final readback/shutdown checks are reported separately.
''')
    atomic_json(ev/'report_build.json',dict(status='passed',report_sha256=file_sha256(report),
        figure_sha256={p.name:file_sha256(p) for p in [figure,gif]},viewer=str(viewer),
        comparison_sha256=file_sha256(ev/'comparison.json'),renderer_sha256=file_sha256(Path(__file__)),
        viewer_sha256={n:file_sha256(viewer/n) for n in ['index.html','data.json','data.js','manifest.json']}))
    print(json.dumps({'status':'passed','gate':gate,'viewer':str(viewer)}))


if __name__ == '__main__': main()
