"""Scientific figures, complete native/source inference viewers and measured report."""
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
from lewam.rich_supervision.preservation_study import RUN_ID,FLOW_SEEDS,ARMS
from lewam.rich_supervision.provenance import atomic_json,file_sha256
from scripts.rich.report_improvements import frame_count
from scripts.rich.report_coverage import inference_gif


def method_name(key):
    if key.startswith('frozen'):return 'Frozen P · reused'
    regime,arm,seed=key.split('_')[:3]
    return f"{'Previous weight1' if regime=='previous' else 'Same data · weight5' if regime=='preserve' else 'Broader data · weight5'} · {'recovery + location' if arm=='combined' else 'recovery only'} · train{seed[1:]}"


def write_viewer(path,data,manifest):
    path.mkdir(parents=True,exist_ok=True);atomic_json(path/'data.json',data)
    (path/'data.js').write_text('window.RECOVERY_DATA = '+json.dumps(data)+';\n')
    shutil.copyfile(ROOT/'scripts/rich/preservation_viewer.html',path/'index.html');atomic_json(path/'manifest.json',manifest)


def main():
    exp=ROOT/'experiments/rich_supervision';ev=exp/'evidence/modal'/RUN_ID;comp=json.loads((ev/'comparison.json').read_text());assert comp['status']=='passed'
    outcomes=comp['outcomes'];expanded=comp['controller_status']=='passed'
    within=comp['combined_vs_recovery'];nets=[r['net'] for key,r in within.items() if key.startswith('expanded')]
    finding=('Expanded-data location supervision beats its matched recovery-only control in every declared training/noise combination.' if nets and all(n>0 for n in nets)
        else 'Expanded-data location supervision underperforms its matched recovery-only control in every declared training/noise combination.' if nets and all(n<0 for n in nets)
        else 'Expanded-data location supervision ties its matched control in every declared training/noise combination.' if nets and all(n==0 for n in nets)
        else 'Expanded-data location supervision does not show a positive paired gain in every declared training/noise combination.' if nets
        else 'The broader recovery source did not pass its coverage gate; only the independent preservation comparison was trained and evaluated.')
    if expanded:
        best_over_frozen=[comp['pairs_vs_frozen'][f'expanded_combined_s{s}_n{n}']['net'] for s in (0,1,7) for n in FLOW_SEEDS]
        finding+=' '+('It also exceeds frozen P in every combination; more independent evaluation is still needed.' if all(v>0 for v in best_over_frozen) else 'It does not consistently exceed frozen P in every combination.')
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.spines.top':False,'axes.spines.right':False})
    figures=[];fig,axes=plt.subplots(1,2,figsize=(13,5.5));fig.subplots_adjust(bottom=.3,top=.8,wspace=.22)
    prefixes=['frozen','previous_recovery_s7','previous_combined_s7','preserve_recovery_s7','preserve_combined_s7']
    names=['Frozen P\nreused','Weight1\nrecovery','Weight1\n+ location','Weight5\nrecovery','Weight5\n+ location']
    for ax,noise in zip(axes,FLOW_SEEDS):
        values=[outcomes[f'{p}_n{noise}']['successes'] for p in prefixes]
        bars=ax.bar(names,values,color=['#64748b','#42657e','#c47a20','#42657e','#c47a20']);ax.bar_label(bars,labels=[f'{v}/30' for v in values],padding=4)
        ax.set_ylim(0,34);ax.set_title(f'Action-noise seed {noise}');ax.set_ylabel('Native successful attempts /30');ax.grid(axis='y',alpha=.15);ax.set_axisbelow(True)
    fig.suptitle('Does stronger preservation protect useful behavior? · measured',fontsize=16)
    fig.text(.05,.06,'Only the preservation weight changes from 1 to 5; same old data, initial P/head, training seed7 and ten complete passes.\nFrozen and weight1 recordings are reused. Same30 familiar validation starts; original P pretraining overlap.',fontsize=10)
    target=exp/'figures/preservation_strength.png';fig.savefig(target,dpi=160);figures.append(target);plt.close(fig)
    if expanded:
        fig,axes=plt.subplots(1,2,figsize=(11,5));fig.subplots_adjust(bottom=.22,top=.77,wspace=.3)
        for ax,arm in zip(axes,ARMS):
            values=np.array([[outcomes[f'expanded_{arm}_s{s}_n{n}']['successes'] for n in FLOW_SEEDS] for s in (0,1,7)])
            ax.imshow(values,vmin=0,vmax=30,cmap='Blues',aspect='auto');ax.set_xticks([0,1],[f'Noise70007\nfrozen21/30',f'Noise170007\nfrozen23/30']);ax.set_yticks([0,1,2],['Fit seed0','Fit seed1','Fit seed7']);ax.set_title('Recovery + location' if arm=='combined' else 'Recovery only')
            for (y,x),v in np.ndenumerate(values):ax.text(x,y,f'{v}/30',ha='center',va='center',color='white' if v>=20 else '#172033',fontsize=16)
        fig.suptitle('Broader recovery data · three independent training seeds',fontsize=16)
        fig.text(.05,.04,'Measured native success; same30 familiar starts reused at both noise seeds.\nSix paired outcomes per arm are correlated, not180 independent validation demonstrations.',fontsize=10)
        target=exp/'figures/preservation_replicas.png';fig.savefig(target,dpi=160);figures.append(target);plt.close(fig)
    histories={label:json.loads((ev/'fits'/label/'history.json').read_text()) for label in comp['fit_entries']}
    fig,axes=plt.subplots(1,3,figsize=(14,5));fig.subplots_adjust(bottom=.3,top=.8,wspace=.35)
    for label,rows in histories.items():
        regime,arm,seed=label.split('_');color='#c47a20' if arm=='combined' else '#42657e'
        if expanded and regime!='expanded':continue
        style={'s0':'--','s1':':','s7':'-'}[seed]
        for ax,key in zip(axes,['action_loss','translation_mae_cm','decoded_action_normalized_rms']):
            ax.plot([r['pass_number'] for r in rows],[r['validation'][key] for r in rows],color=color,linestyle=style,label=f'{arm} {seed}')
            ax.set_xlabel('Complete dataset passes');ax.grid(alpha=.15)
    for ax,label in zip(axes,['Validation flow action loss','Relative translation MAE (cm)','Decoded-action drift (normalized RMS)']):ax.set_ylabel(label)
    axes[0].legend(frameon=False,fontsize=8);fig.suptitle('Fixed learning diagnostics · every pass retained',fontsize=16)
    fig.text(.04,.04,'512 fixed familiar validation histories per diagnostic. Geometry is a reconstructed proxy; loss/location improvement alone is not native task success.',fontsize=9)
    target=exp/'figures/preservation_learning.png';fig.savefig(target,dpi=160);figures.append(target);plt.close(fig)
    viewer=ROOT.parent/'artifacts/preservation_viewer';viewer.mkdir(parents=True,exist_ok=True);methods=[]
    for m in comp['methods']:methods.append(dict(**m,name=method_name(m['key'])+f" · noise{m['flow_seed']}"))
    def crop(pair):
        method,index=pair;key=method['key'];native=comp['videos'][f'{key}/env_{index}.mp4'];source=Path(native['local']);assert file_sha256(source)==native['sha256']
        relative=f'agent/{key}/env_{index}.mp4';target=viewer/relative;target.parent.mkdir(parents=True,exist_ok=True);count=comp['traces'][key]['executed_steps'][index]
        if not target.exists():subprocess.run(['ffmpeg','-v','error','-y','-i',str(source),'-vf','crop=224:224:16:16','-an','-c:v','libx264','-crf','22','-preset','veryfast','-threads','1','-frames:v',str(count),'-movflags','+faststart',str(target)],check=True)
        assert frame_count(target)==count
        return (key,index),(relative,dict(sha256=file_sha256(target),native_sha256=native['sha256'],source=native['remote'],frames=count,derivation='agent crop224:224:16:16; trim executed steps; x264crf22'))
    with ThreadPoolExecutor(4) as pool:cropped=dict(pool.map(crop,[(m,i) for m in methods for i in range(30)]))
    rows=[];video_manifest={};ids=outcomes['frozen_n70007']['episode_ids']
    for i,episode in enumerate(ids):
        attempts=[]
        for m in methods:
            relative,metadata=cropped[(m['key'],i)];video_manifest[relative]=metadata
            attempts.append(dict(video=relative,success=outcomes[m['key']]['episode_successes'][i],source_sha256=metadata['native_sha256']))
        rows.append(dict(episode=episode,attempts=attempts))
    write_viewer(viewer,dict(methods=methods,rows=rows,finding=finding,scope=f"{comp['new_native_rollouts']} new +180 reused native recordings; same30 familiar validation starts, P pretraining overlap."),dict(status='passed',videos=video_manifest,comparison_sha256=file_sha256(ev/'comparison.json')))
    # All160 NEW training source recordings, including every failure and control.
    source_root=viewer/'sources';source_root.mkdir(exist_ok=True);source_methods=[];source_manifest={};source_rows=[]
    source_records=list(comp['source_videos'].values())
    for noise in FLOW_SEEDS:
        for perturbed in (False,True):source_methods.append(dict(name=f"{'Disturbed' if perturbed else 'Control'} · noise{noise}",flow_seed=noise,perturbed=perturbed,successes=sum(r['record']['native_success'] and r['record']['flow_seed']==noise and r['record']['perturbed']==perturbed for r in source_records)))
    for episode in sorted({r['record']['episode_id'] for r in source_records}):
        attempts=[]
        for m in source_methods:
            row=next(r for r in source_records if r['record']['episode_id']==episode and r['record']['flow_seed']==m['flow_seed'] and r['record']['perturbed']==m['perturbed'])
            relative='clips/'+row['record']['label']+'.mp4';target=source_root/relative;target.parent.mkdir(exist_ok=True)
            if not target.exists():shutil.copyfile(row['local'],target)
            assert file_sha256(target)==row['sha256'];source_manifest[relative]=dict(sha256=row['sha256'],source=row['remote'],frames=frame_count(target))
            attempts.append(dict(video=relative,success=row['record']['native_success'],source_sha256=row['sha256']))
        source_rows.append(dict(episode=episode,attempts=attempts))
    if source_rows:write_viewer(source_root,dict(methods=source_methods,rows=source_rows,finding='All fixed source controls and disturbed attempts are retained. Completion alone does not establish an eligible recovery; the coverage gate also checks its matched control, displacement and no pulse success.',scope='TRAIN source recordings; frames sampled every fourth executed step plus terminal success frames. These are not validation scores.'),dict(status='passed',videos=source_manifest))
    gif=exp/'figures/preservation_first_demo.gif'
    right=next(i for i,m in enumerate(methods) if m['key']==('expanded_combined_s7_n70007' if expanded else 'preserve_combined_s7_n70007'))
    inference_gif(viewer/rows[0]['attempts'][0]['video'],viewer/rows[0]['attempts'][right]['video'],gif,'Frozen P · noise70007','Weight5 + location · noise70007');figures.append(gif)
    strength='\n'.join(f"| {method_name(prefix)} | {outcomes[f'{prefix}_n70007']['successes']}/30 | {outcomes[f'{prefix}_n170007']['successes']}/30 |" for prefix in prefixes)
    replica='\n'.join(f"| {seed} | {arm} | {outcomes[f'expanded_{arm}_s{seed}_n70007']['successes']}/30 | {outcomes[f'expanded_{arm}_s{seed}_n170007']['successes']}/30 |" for seed in (0,1,7) for arm in ARMS) if expanded else 'Expanded fits were gated off; no scores exist.'
    coverage='\n'.join(f"| {label} | {entry['coverage']['examples']} | 10 | {entry['updates']} | {entry['coverage']['total_presentations']} |" for label,entry in comp['fit_entries'].items())
    verify=json.loads((ev/'source_verification.json').read_text());gate=verify['gate'];source_text=f"{verify['accepted_traces']} qualifying traces across {len(gate['successful_training_demos'])} distinct TRAIN demonstrations, supplying {verify['accepted_action_rows']} post-pulse actions. Minimum20 gate {'passed' if gate['passed'] else 'failed'}; no threshold relaxation or replacement attempts."
    report=exp/'PRESERVATION_EXPANSION_REPORT.md';report.write_text(f'''# Stronger preservation and broader recovery data

**Measured:** {finding}

The [completed regression audit](PRESERVATION_AUDIT_REPORT.md) found six insertion,
four hanging and one assembly-loss regression among11 lost successes. That selected
TRAIN insertion starts for the fixed new source plan. All results below use original
P initialization and fixed pass10 endpoints; no checkpoint was chosen after scoring.

## Stronger preservation on the same data

![Preservation strength](figures/preservation_strength.png)

| Recipe (fit seed7) | Noise70007 | Noise170007 |
|---|---:|---:|
{strength}

Only the teacher-preservation loss weight changes from1 to5 in this comparison.
Data/order/head, learning rates, trainable layers, normalization and ten full passes
match. The old-data results have one training seed; they are not three replicas.

## Broader verified data and independent training seeds

{source_text} The160 new attempts span40 new eligible TRAIN demos with controls,
fixed disturbances and two source noise seeds. Original seven traces are reused.
The teacher is frozen P: this remains success-filtered self-imitation, not an
independent stronger expert or correction actions from validation failures.

{('![Three training seeds](figures/preservation_replicas.png)' if expanded else '**Pending/blocked:** no expanded fit was launched because verified source coverage did not reach the fixed gate.')}

| Training seed | Arm | Noise70007 | Noise170007 |
|---|---|---:|---:|
{replica}

The six expanded endpoints were declared in advance, regardless of preservation
scores. Within each training seed the two arms share data order and initialization;
only the combined arm sends capped location gradients into the policy. Comparing
expanded versus old data is directly matched at training seed7. Variation across
seeds0,1,7 measures training sensitivity; the old-data comparison does not have
three-seed coverage. One noise seed is not one independent training run.

![Learning diagnostics](figures/preservation_learning.png)

| New endpoint | Eligible action-start rows | Full passes | Updates | Presentations |
|---|---:|---:|---:|---:|
{coverage}

Every eligible ordinary and accepted recovery action-start row is seen exactly
once per pass, ten times total; all120 ordinary TRAIN demos remain represented.
The final short batch is retained. Four pulse actions are excluded and recovery
histories restart afterward. Full optimizer/head/RNG/exposure state is saved each
pass, with source/checkpoint hashes and independent CPU readback. The shared head
warms for five full TRAIN passes; validation is diagnostic only. Native early
encoder prefixes are cached; trainable layers recompute every update. Additional
location gradients are nonzero and capped at10% for encoder and projector before
clipping. No inference coordinates or new task-stage input is supplied.

## Watch every inference and source attempt

[Native inference player](http://127.0.0.1:4187/) contains {comp['new_native_rollouts']} new and180
reused recordings on the SAME30 familiar validation starts. Reused frozen/weight1
references are labelled reused;660 recordings at full completion are not660
independent demonstrations. Actual agent panels are cropped from native composites
and trimmed to execution masks; originals and derivation hashes remain preserved.

[All160 new TRAIN source attempts](http://127.0.0.1:4187/sources/) include every
control, failed disturbance and successful continuation. Original32 source attempts
remain in the [earlier source player](http://127.0.0.1:4184/).

![First fixed validation start](figures/preservation_first_demo.gif)

## Evidence and practical limits

Matched native comparisons verify all initial fields, controller settings, budgets,
constructor seeds and common episode-noise bytes. All numeric traces and recordings
are independently read back; checkpoint/config identities, frozen buffers, all
per-pass checkpoint hashes, action targets/windows, gradient streams and exact
exposure counts pass CPU checks. Recovery geometry is checked against fixed start/
middle/end recorded images; ordinary geometry remains a simulator-version proxy.
The first offline audit's trace-I/O interruption and pre-submission CLI error remain
preserved; four completed cases were reused, fifteen continued, no scored retry.

Original P saw the pool during pretraining; previous validation diagnostics informed
this engineering recipe. No unseen-generalization or robust statistical-superiority
claim follows from these familiar starts and three training seeds. Every unfavorable
seed is retained. No automatic checkpoint promotion, sealed TEST labels/evaluation
or final four-arm study. Requested-function resource proxy **${comp['resource_proxy_usd_not_invoice']:.3f}**,
not an invoice; build/startup/storage/egress excluded. RLM resources/ledgers untouched.

[Fixed contract](PRESERVATION_EXPANSION_RUN.md),
[paired numeric outcomes](evidence/modal/{RUN_ID}/comparison.json),
[source gate](evidence/modal/{RUN_ID}/source_verification.json).
Bulky datasets, cache, checkpoints, gradients, noise and full videos stay outside
Git on dedicated Volume `lewam-rich-supervision-storage` under
`/results/rich_supervision/modal/{RUN_ID}/`, native checkpoint policies in its
`checkpoints.json`, and final archive `/artifacts/preservation/{RUN_ID}/`.
''')
    atomic_json(ev/'report_build.json',dict(status='passed',report_sha256=file_sha256(report),figure_sha256={p.name:file_sha256(p) for p in figures},
        comparison_sha256=file_sha256(ev/'comparison.json'),viewer=str(viewer),sources_viewer=str(source_root),native_recordings=len(video_manifest),source_recordings=len(source_manifest),
        viewer_sha256={name:file_sha256(viewer/name) for name in ('index.html','data.json','data.js','manifest.json')},renderer_sha256=file_sha256(Path(__file__))))
    print(json.dumps(dict(status='passed',finding=finding)),flush=True)


if __name__=='__main__':main()
