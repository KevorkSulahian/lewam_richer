"""Measured paired-fit report, scientific figures and all 180 inference recordings."""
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
from lewam.rich_supervision.self_recovery import RUN_ID,FLOW_SEEDS
from lewam.rich_supervision.provenance import atomic_json,file_sha256
from scripts.rich.report_coverage import inference_gif
from scripts.rich.report_improvements import frame_count


def main():
    exp=ROOT/'experiments/rich_supervision';ev=exp/'evidence/modal'/RUN_ID/'self_recovery_fit'
    comp=json.loads((ev/'comparison.json').read_text());assert comp['status']=='passed'
    outcomes=comp['outcomes'];arms=['frozen','ordinary','recovery'];names=['Frozen P','Ordinary fine-tune','Recovery fine-tune']
    deltas=[comp['pairs'][f'recovery_{seed}']['net'] for seed in FLOW_SEEDS]
    if all(d>0 for d in deltas):
        finding='Recovery wins at both declared noise seeds in this small pilot; independent training replicas are still needed.'
    elif any(d>0 for d in deltas):finding='Recovery gives mixed results across noise seeds; there is no consistent gain over frozen P.'
    elif all(d==0 for d in deltas):finding='Recovery ties frozen P at both noise seeds; this pilot shows no task-success gain.'
    else:finding='Recovery does not improve on frozen P at either noise seed.'
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':11,'axes.spines.top':False,'axes.spines.right':False})
    fig,ax=plt.subplots(figsize=(10,6));fig.subplots_adjust(bottom=.24,top=.79,left=.1,right=.94)
    x=np.arange(3)
    for j,(seed,color) in enumerate(zip(FLOW_SEEDS,['#42657e','#c47a20'])):
        values=[outcomes[f'{arm}_{seed}']['successes'] for arm in arms]
        bars=ax.bar(x+(j-.5)*.32,values,.29,color=color,label=f'Action seed {seed}');ax.bar_label(bars,labels=[f'{v}/30' for v in values],padding=4)
    ax.set_xticks(x,names);ax.set_ylim(0,33);ax.set_yticks(range(0,31,5));ax.set_ylabel('Native successful attempts /30');ax.legend(frameon=False)
    ax.grid(axis='y',alpha=.15);ax.set_axisbelow(True);fig.suptitle('Matched recovery action learning · measured',fontsize=17)
    fig.text(.04,.06,'180 rollouts: the same 30 familiar starts reused across three policies and two noise seeds.\nTwo P-initialized fits, 1,280 equal updates each; fixed endpoints, one fit seed.\nOriginal P saw this pool during pretraining. No unseen-generalization or independent 60-demo claim.',fontsize=10)
    figure=exp/'figures/self_recovery_fit_scores.png';fig.savefig(figure,dpi=160);plt.close(fig)
    histories={arm:json.loads((ev/'training'/arm/'history.json').read_text()) for arm in arms[1:]}
    fig,axes=plt.subplots(1,2,figsize=(11,4.8));fig.subplots_adjust(bottom=.2,top=.8,wspace=.3)
    for arm,color in [('ordinary','#42657e'),('recovery','#c47a20')]:
        rows=histories[arm];updates=[r['updates'] for r in rows]
        axes[0].plot(updates,[r['validation']['action_loss'] for r in rows],marker='o',color=color,label=arm)
        axes[1].plot(updates,[r['validation']['decoded_action_normalized_rms'] for r in rows],marker='o',color=color,label=arm)
    for ax in axes:ax.set_xlabel('Completed optimizer updates');ax.grid(alpha=.15);ax.legend(frameon=False)
    axes[0].set_ylabel('Validation native flow action loss');axes[1].set_ylabel('Decoded action drift · normalized RMS')
    fig.suptitle('Learning diagnostics · measured; checkpoint endpoints fixed',fontsize=16)
    fig.text(.04,.035,'Action loss uses 512 fixed familiar validation histories. Drift uses 16 shared-noise histories. Neither metric is task success.',fontsize=9)
    learning=exp/'figures/self_recovery_fit_learning.png';fig.savefig(learning,dpi=160);plt.close(fig)
    viewer=ROOT.parent/'artifacts/self_recovery_fit_viewer';viewer.mkdir(parents=True,exist_ok=True)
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
    shutil.copyfile(ROOT/'scripts/rich/self_recovery_fit_viewer.html',viewer/'index.html')
    atomic_json(viewer/'manifest.json',dict(status='passed',videos=videos,comparison_sha256=file_sha256(ev/'comparison.json')))
    gif=exp/'figures/self_recovery_fit_first_demo.gif'
    inference_gif(viewer/rows[0]['attempts'][0]['video'],viewer/rows[0]['attempts'][2]['video'],gif,
        'Frozen P · noise70007','Recovery fine-tune · noise70007')
    table='\n'.join(f"| {name} | {outcomes[f'{arm}_70007']['successes']}/30 | {outcomes[f'{arm}_170007']['successes']}/30 |" for arm,name in zip(arms,names))
    paired_table='\n'.join(f"| {seed} | {comp['pairs'][f'recovery_{seed}']['gained']} | {comp['pairs'][f'recovery_{seed}']['lost']} | {comp['pairs'][f'recovery_{seed}']['net']:+d} |" for seed in FLOW_SEEDS)
    report=exp/'SELF_RECOVERY_FIT_REPORT.md'
    report.write_text(f'''# Does learning successful recoveries help?

**Measured:** {finding} Keep frozen P as the reference pending independent replicas.

![Matched native task scores](figures/self_recovery_fit_scores.png)

| Policy | Action seed 70007 | Action seed 170007 |
|---|---:|---:|
{table}

| Recovery versus frozen | Gained starts | Lost starts | Net |
|---|---:|---:|---:|
{paired_table}

These are 180 rollouts on the same 30 familiar starts, not 180 independent examples.
Each comparison matches starting state, image, controller values, constructor seed,
budget and per-episode action-noise draws. No endpoint was picked after evaluation.
All results, including any worse seed, are retained. Both new fits start from the
same fully trained P checkpoint; neither is training from scratch.

## What changed

The prior scripted teachers failed their reliability gate. The frozen policy itself
then completed 7 disturbed continuations with successful matching controls across 5
TRAIN demonstrations. All 32 source attempts remain in the
[source report](SELF_RECOVERY_REPORT.md); its minimum-four gate stayed unchanged.
The resulting 1,894 post-disturbance actions are success-filtered self-imitation,
not stronger independent expert labels or actual learner-failure corrections.

Both fits take 1,280 updates, batch 64, seed 7, same AdamW LR 1e-5 and gradient clip 1.
The recovery arm substitutes 16 verified recovery samples for 16 ordinary samples;
the first 48 ordinary samples and first 16 preservation histories match exactly.
Both visual encoders stay frozen and use identical cached native features; native
non-encoder parameters, including the action generator, can adapt. Native flow
action loss plus same-noise velocity preservation coefficient 1 is used in both.
Original P normalization and exact model-config bytes are preserved. There are
five 256-update blocks, not five complete passes through every data sample.

![Learning and action drift](figures/self_recovery_fit_learning.png)

Validation action loss and action drift describe model behavior, not robot success.
The small recovery set is repeatedly sampled; this does not establish that data
quantity, full-policy fitting options or other reliable teachers have been exhausted.
One fit seed and two action-noise seeds cannot establish a robust general gain.

## Watch the inference

The [paired player](http://127.0.0.1:4185/) contains all 180 real native recordings.
Select any of 30 starts and six policy/noise combinations. The example below is
the first fixed validation start at the first noise seed, regardless of outcome.
The player shows the actual agent panel cropped from the native composite recording,
trimmed at each attempt's last executed step. Full originals and their hashes are retained.

![First fixed validation start](figures/self_recovery_fit_first_demo.gif)

## Evidence and limitations

Eight canonical tests passed without skips, including native temporal-sampler
equivalence at episode boundaries. Independent CPU examination verified both
checkpoint hashes, exact frozen encoder tensors, changed action-generator tensors,
all 2,560 finite gradient records, exact cached action targets and original action
normalization. All four disturbance actions are excluded from each accepted trace;
histories and future masks never cross continuation boundaries. Strict native
checkpoint reloads passed. Full evaluation traces, noise hashes and all 180 videos
were independently read back; paired starts and shared noise bytes match.

Original P saw the full demonstration pool during pretraining; earlier validation
diagnostics informed the targeted stage. This is familiar-data engineering, not
unseen-generalization evidence. The sealed 50-episode test and final four-arm study
remain untouched. Historical uncontrolled-evaluator variation stays separate.

The initial image-build/frame-transport errors and the fitting app's pre-submission
connection failure remain preserved. Automatic completion later stopped because the GIF helper expected a square agent video while native recordings contain three panels. The report now crops the actual agent panel and trims inactive tails; the original failure and all full recordings are retained. No failed scored rollout or fit was rerun.
The detached controller sequences bounded single-use jobs on the dedicated LeWAM
Volume. Checkpoints, cached latents, full traces and videos stay outside Git at
`/results/rich_supervision/modal/{RUN_ID}/self_recovery_fit/` and the checkpoint
locations in the [registry](evidence/modal/{RUN_ID}/self_recovery_fit/training/checkpoints.json).

See [independent verification](evidence/modal/{RUN_ID}/self_recovery_fit/comparison.json)
and the [precommitted fit contract](SELF_RECOVERY_FIT_RUN.md). The total retained
requested-function resource proxy is ${comp['resource_proxy_usd_not_invoice']:.3f},
not an invoice; build/startup/storage/egress excluded. Final project-only shutdown
and persistent report readback are recorded separately. RLM resources are unchanged.
''')
    atomic_json(ev/'report_build.json',dict(status='passed',report_sha256=file_sha256(report),
        figure_sha256={p.name:file_sha256(p) for p in [figure,learning,gif]},viewer=str(viewer),
        comparison_sha256=file_sha256(ev/'comparison.json'),renderer_sha256=file_sha256(Path(__file__)),
        viewer_sha256={n:file_sha256(viewer/n) for n in ['index.html','data.json','data.js','manifest.json']}))
    print(json.dumps(dict(status='passed',finding=finding,viewer=str(viewer))))


if __name__=='__main__':main()
