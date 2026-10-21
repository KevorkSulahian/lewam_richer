"""Measured full-pass learning curves and all reused/new native inference videos."""
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import json
import shutil
import subprocess
import sys
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
from lewam.rich_supervision.recovery_location import RUN_ID,FLOW_SEEDS
from lewam.rich_supervision.provenance import atomic_json,file_sha256
from scripts.rich.report_coverage import inference_gif
from scripts.rich.report_improvements import frame_count


def main():
    exp=ROOT/'experiments/rich_supervision';ev=exp/'evidence/modal'/RUN_ID/'recovery_location'
    comp=json.loads((ev/'comparison.json').read_text());assert comp['status']=='passed'
    outcomes=comp['outcomes'];arms=['frozen','recovery','combined'];names=['Frozen P (reused)','Recovery · ten passes','Recovery + location · ten passes']
    deltas=[comp['pairs'][f'combined_vs_recovery_{seed}']['net'] for seed in FLOW_SEEDS]
    finding=('Location supervision improves on the matched recovery-only control at both declared noise seeds; independent training replicas remain necessary.' if all(d>0 for d in deltas)
        else 'Location supervision ties the matched recovery-only control at both seeds.' if all(d==0 for d in deltas)
        else 'Location supervision does not show a consistent improvement over the matched recovery-only control across both noise seeds.')
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.spines.top':False,'axes.spines.right':False})
    fig,ax=plt.subplots(figsize=(11,6));fig.subplots_adjust(bottom=.26,top=.83)
    for j,(seed,color) in enumerate(zip(FLOW_SEEDS,['#42657e','#c47a20'])):
        values=[outcomes[f'{arm}_{seed}']['successes'] for arm in arms]
        bars=ax.bar(np.arange(3)+(j-.5)*.32,values,.29,color=color,label=f'Action seed {seed}');ax.bar_label(bars,labels=[f'{v}/30' for v in values],padding=4)
    ax.set_xticks(np.arange(3),names);ax.set_ylim(0,34);ax.set_ylabel('Native successful attempts /30');ax.legend(frameon=False);ax.grid(axis='y',alpha=.15);ax.set_axisbelow(True)
    fig.suptitle('Does location supervision help recovery learning? · measured',fontsize=16)
    fig.text(.07,.055,'120 new rollouts + 60 reused frozen recordings; the same 30 familiar starts at two noise seeds.\nEach new fit: 58,623 action-start examples × 10 complete passes = 586,230 presentations, 9,160 updates.\nOriginal P saw this demonstration pool during pretraining. One fit seed; no unseen-generalization claim.',fontsize=9)
    figure=exp/'figures/recovery_location_scores.png';figure.parent.mkdir(exist_ok=True);fig.savefig(figure,dpi=160);plt.close(fig)
    histories={arm:json.loads((ev/arm/'history.json').read_text()) for arm in arms[1:]}
    fig,axes=plt.subplots(1,3,figsize=(14,4.8));fig.subplots_adjust(bottom=.2,top=.8,wspace=.35)
    for arm,color in [('recovery','#42657e'),('combined','#c47a20')]:
        rows=histories[arm];passes=[r['pass_number'] for r in rows]
        for ax,key in zip(axes,['action_loss','translation_mae_cm','decoded_action_normalized_rms']):
            ax.plot(passes,[r['validation'][key] for r in rows],color=color,marker='o',markersize=3,label=arm)
            ax.set_xlabel('Complete dataset passes');ax.grid(alpha=.15);ax.legend(frameon=False)
    for ax,label in zip(axes,['Validation flow action loss','Relative translation MAE (cm)','Decoded action drift (normalized RMS)']):ax.set_ylabel(label)
    fig.suptitle('Learning diagnostics · fixed initial and pass1–10 measurements',fontsize=16)
    fig.text(.04,.04,'512 fixed familiar validation histories. Geometry is a reconstructed proxy. Lower loss/location error alone does not prove task-success improvement.',fontsize=9)
    learning=exp/'figures/recovery_location_learning.png';fig.savefig(learning,dpi=160);plt.close(fig)
    viewer=ROOT.parent/'artifacts/recovery_location_viewer';viewer.mkdir(parents=True,exist_ok=True)
    methods=[]
    for seed in FLOW_SEEDS:
        for arm,name in zip(arms,names):methods.append(dict(name=f'{name} · {seed}',arm=arm,flow_seed=seed,successes=outcomes[f'{arm}_{seed}']['successes']))
    ids=outcomes['frozen_70007']['episode_ids'];rows=[];videos={}
    # Native videos are 736x288 composites: agent, dataset and goal panels.
    # Preserve their verified originals; display only the actual agent panel,
    # trimmed to the recorded execution mask (no inactive-environment tail).
    def crop_agent(pair):
        label,index=pair;name=f'env_{index}.mp4';record=comp['videos'][f'{label}/{name}']
        original=Path(record['local']);assert file_sha256(original)==record['sha256']
        relative=f'agent/{label}/{name}';target=viewer/relative;target.parent.mkdir(parents=True,exist_ok=True)
        executed=comp['traces'][label]['executed_steps'][index]
        if not target.exists():
            subprocess.run(['ffmpeg','-v','error','-y','-i',str(original),'-vf','crop=224:224:16:16',
                '-an','-c:v','libx264','-crf','22','-preset','veryfast','-threads','1',
                '-frames:v',str(executed),'-movflags','+faststart',str(target)],check=True)
        assert frame_count(target)==executed
        return (label,index),(relative,dict(sha256=file_sha256(target),source=record['remote'],
            native_sha256=record['sha256'],frames=executed,derivation='agent crop224:224:16:16; trim to executed steps; x264crf22'))
    with ThreadPoolExecutor(4) as pool:
        cropped=dict(pool.map(crop_agent,[(f"{m['arm']}_{m['flow_seed']}",i) for m in methods for i in range(30)]))
    for index,episode in enumerate(ids):
        attempts=[]
        for m in methods:
            label=f"{m['arm']}_{m['flow_seed']}";source=outcomes[label]
            # Native filenames contain the vector-environment index, not the source episode ID.
            name=f'env_{index}.mp4'
            if name not in source['videos']:raise ValueError(f'Missing native vector-environment video: {name}')
            record=comp['videos'][f'{label}/{name}'];relative,metadata=cropped[(label,index)]
            videos[relative]=metadata
            attempts.append(dict(video=relative,success=source['episode_successes'][index],source_sha256=record['sha256']))
        rows.append(dict(episode=episode,attempts=attempts))
    data=dict(methods=methods,rows=rows,finding=finding)
    atomic_json(viewer/'data.json',data);(viewer/'data.js').write_text('window.RECOVERY_DATA = '+json.dumps(data)+';\n')
    shutil.copyfile(ROOT/'scripts/rich/recovery_location_viewer.html',viewer/'index.html')
    atomic_json(viewer/'manifest.json',dict(status='passed',videos=videos,comparison_sha256=file_sha256(ev/'comparison.json')))
    gif=exp/'figures/recovery_location_first_demo.gif'
    inference_gif(viewer/rows[0]['attempts'][0]['video'],viewer/rows[0]['attempts'][2]['video'],gif,
        'Frozen P · noise70007','Recovery + location · noise70007')
    table='\n'.join(f"| {name} | {outcomes[f'{arm}_70007']['successes']}/30 | {outcomes[f'{arm}_170007']['successes']}/30 |" for arm,name in zip(arms,names))
    pairs='\n'.join(f"| {seed} | {comp['pairs'][f'combined_vs_recovery_{seed}']['gained']} | {comp['pairs'][f'combined_vs_recovery_{seed}']['lost']} | {comp['pairs'][f'combined_vs_recovery_{seed}']['net']:+d} |" for seed in FLOW_SEEDS)
    report=exp/'RECOVERY_LOCATION_REPORT.md'
    report.write_text(f'''# Ten full passes with recovery and location supervision

**Measured:** {finding}

![Native success](figures/recovery_location_scores.png)

| Policy | Noise70007 | Noise170007 |
|---|---:|---:|
{table}

| Combined versus matched recovery control | Gained starts | Lost starts | Net |
|---|---:|---:|---:|
{pairs}

Both new fits started from the original fully trained P checkpoint. Every eligible
ordinary/recovery action-start row appeared exactly once in each of ten complete
passes: **58,623 rows, 586,230 presentations and 9,160 updates per arm**, including
all120 TRAIN demos and seven verified recovery traces (1,894 actions across five
source demos). These windows are not independent demonstrations. All four pulse
actions are excluded and histories restart afterwards. There was no sampling cap
or dropped final minibatch. Checkpoint endpoints were fixed at pass10.

## What the location supervision changes

Both fits adapt the action generator and final visual block/keypoint/projector,
use the same per-pass example order and initial head, and preserve original P
normalization/config. A 15-value auxiliary predictor learns frame/stand and
hole/frame relative positions and orientations. Both heads train; only the combined
arm sends location gradients into the image encoder. Those additional gradients
are measured and capped at10% of the action+teacher-preservation gradient norm for
both the visual tail and projector before clipping. Nonzero policy gradients are
verified every update. Inputs at inference remain images; no coordinates are supplied.
The shared head first saw five complete TRAIN passes on frozen original P features.

![Learning diagnostics](figures/recovery_location_learning.png)

Diagnostics use512 fixed familiar TRAIN and512 validation histories, while training
coverage includes every eligible row ten times. Lower action loss or location error
alone does not establish higher native task success. Ten passes satisfy the repeated
exposure requirement; they do not prove the optimization or data are exhausted.
The older short-run recovery model used a different trainability/update budget and
is not the matched control here. The new recovery-only control matches both.

## Watch inference

[Open all180 recordings](http://127.0.0.1:4186/):120 newly scored and60 reused frozen
references from the completed recovery pilot. This is the same30 familiar starts
reused across policies and noise seeds. The player crops the actual224px agent
panel from each native composite and trims to actual executed steps; full originals
and source/derived hashes are retained. This example is the first fixed validation
start at noise70007, irrespective of outcome.

![First fixed start](figures/recovery_location_first_demo.gif)

## Verification and limits

The first preparation-only parity check failed because it mixed batch4 native and batch128 cached computations. Its source/error/cost are preserved; no fit ran. The corrected check uses the same128-image batch in both paths with unchanged tolerances. Native cached-tail outputs and gradients agree with the full encoder before and
after an update. Only immutable early blocks are cached; trainable blocks recompute
each update. All21 fixed recovery RGB reconstruction checks passed the preset
MAE<=1/255-scale gate. Ordinary location labels remain simulator-version reconstructed
proxies; they are not human annotations. Independent CPU verification checks every
normalized action/window, exact frozen tensors/config, changed trainable parameters,
all18,320 finite updates, per-update gradient caps and min=max10 row exposures.
Native strict reloads, initial-state/controller/budget and shared episode-noise byte
checks passed. Every native video and numeric trace is independently read back.

Original P saw the entire demonstration pool during pretraining; earlier validation
diagnostics informed this recipe. One fit seed and two action-noise seeds do not
establish independent robust generalization. Recovery targets are success-filtered
self-imitation, not a stronger independent expert. No checkpoint is automatically
promoted. Sealed TEST labels/rollouts and the final four-arm study remain untouched.

[Precommitted contract](RECOVERY_LOCATION_RUN.md),
[coverage/control evidence](evidence/modal/{RUN_ID}/recovery_location/runtime_verification.json),
[matched outcomes](evidence/modal/{RUN_ID}/recovery_location/comparison.json).
Bulky caches/checkpoints/resume states/traces/videos stay outside Git on the dedicated
LeWAM Volume at `/results/rich_supervision/modal/{RUN_ID}/recovery_location/` and
checkpoint paths in `checkpoints.json`. Source/checkpoint hashes are retained.
Requested-function resource proxy: **${comp['resource_proxy_usd_not_invoice']:.3f}**,
not an invoice; build/startup/storage/egress excluded. RLM resources remain separate.
''')
    atomic_json(ev/'report_build.json',dict(status='passed',report_sha256=file_sha256(report),figure_sha256={p.name:file_sha256(p) for p in [figure,learning,gif]},
        viewer=str(viewer),comparison_sha256=file_sha256(ev/'comparison.json'),renderer_sha256=file_sha256(Path(__file__)),
        viewer_sha256={n:file_sha256(viewer/n) for n in ['index.html','data.json','data.js','manifest.json']}))
    print(json.dumps(dict(status='passed',finding=finding,viewer=str(viewer))),flush=True)


if __name__=='__main__':main()
