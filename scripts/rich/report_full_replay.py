"""Build standalone measured research figures and a paired inference viewer."""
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
from PIL import Image,ImageDraw

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
from lewam.rich_supervision.provenance import atomic_json,file_sha256,utc_now


def first(values):
    return min((x for x in values if x is not None),default=None)


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--run-id',default='full-replay-20261020-v1');args=p.parse_args()
    import modal
    volume=modal.Volume.from_name('lewam-rich-supervision-storage')
    exp=ROOT/'experiments/rich_supervision';ev=exp/'evidence/modal'/args.run_id/'full_replay'
    comp=json.loads((ev/'comparison.json').read_text())
    assert comp['status']=='compared' and not comp['test_evaluated'] and not comp['training']
    outs=[json.loads((ev/f'repeat_{i}/outcome.json').read_text()) for i in [0,1]]
    costs=[json.loads((ev/f'compute_{i}.json').read_text()) for i in [0,1]]
    total_cost=sum(cost['estimated_usd'] for cost in costs)
    atomic_json(ev/'total_compute_estimate.json',{'kind':'requested_function_resource_proxy_not_invoice','estimated_usd':total_cost,'calls':costs})
    out=ROOT.parent/'artifacts/full_replay_viewer';out.mkdir(parents=True,exist_ok=True)
    rows=[];video_hashes={}
    for env,episode in enumerate(comp['episodes']):
        rows.append({'index':env,'episode':episode['episode_id'],'budget':2*episode['goal_offset'],
            'flags':[o['full_result']['episode_successes'][env] for o in outs],
            'executed':[comp['numeric']['actions'][f'{side}_executed_counts'][env] for side in ['left','right']],
            'first_action_difference':comp['channels']['actions']['first_step_by_environment'][env]})
    events=comp['first_events'];finding=(f"First observed trace difference: action index {events[0]['step']} in {events[0]['channel']}. This locates an observed mismatch; it does not establish its cause." if events else 'No mismatch observed over shared complete action/state traces. Two agreeing replays do not prove general determinism or resolve earlier differing runs.')
    all_equal=(comp['numeric']['actions']['executed']['equal'] and comp['numeric']['post_states']['executed']['equal'] and comp['numeric']['actions']['lengths_equal'] and comp['numeric']['actions']['execution_masks_equal_on_shared_steps'])
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.spines.top':False,'axes.spines.right':False})
    fig,axes=plt.subplots(2,2,figsize=(12,8.5));fig.subplots_adjust(top=.82,bottom=.14,hspace=.6,wspace=.33)
    fig.suptitle('Complete replay of the unchanged policy',x=.05,y=.97,ha='left',fontsize=20,fontweight='bold')
    fig.text(.05,.91,f"Same 20 familiar starts · two fresh containers · native budgets · no training",color='#475569')
    fig.text(.05,.87,f"Observed diagnostic task counts: {comp['successes'][0]}/20 and {comp['successes'][1]}/20. Historical 16/20 and 13/20 scores remain intact.",color='#475569')
    for axis,key,title,units,color in [(axes[0,0],'actions','Executed action differences','Max |action delta|','#0072b2'),(axes[0,1],'post_states','Post-action physics differences','Max |state delta| · mixed units','#b45309')]:
        values=comp['numeric'][key]['executed']['per_step_max_absolute_finite_difference'];ys=[np.nan if v is None else v for v in values]
        axis.plot(range(len(ys)),ys,color=color,lw=1.5);axis.set_title(title,loc='left');axis.set_xlabel('Action index · zero based');axis.set_ylabel(units)
        upper=max((v for v in values if v is not None),default=0);axis.set_yscale('symlog',linthresh=1e-10);axis.set_ylim(0,upper*1.2 if upper else 1e-8);axis.grid(alpha=.17)
        if not upper:axis.text(.05,.5,'Exact difference = 0',transform=axis.transAxes,color='#475569')
    masks=[comp['numeric']['actions'][f'{side}_executed_counts'] for side in ['left','right']]
    x=np.arange(1,21);axes[1,0].plot(x,masks[0],'-o',color='#64748b',ms=3,label='Replay 1');axes[1,0].plot(x,masks[1],'--x',color='#0072b2',ms=4,label='Replay 2')
    axes[1,0].set_title('Actually executed actions per start',loc='left');axes[1,0].set_xlabel('Shared start · one based');axes[1,0].set_ylabel('Simulator actions');axes[1,0].set_ylim(bottom=0);axes[1,0].set_xticks([1,5,10,15,20]);axes[1,0].grid(alpha=.17);axes[1,0].legend()
    ax=axes[1,1];ax.axis('off')
    lines=['First observed differences · zero-based indices']
    for key,label in [('policy_input_hashes','Raw policy image'),('actions','Executed action'),('post_states','Post-action state')]:
        loc=comp['channels'][key]['first_step_env'];lines.append(f"{label}: "+('none' if loc is None else f"step {loc[0]}, start {loc[1]+1}"))
    for key,label in [('latent_history_sha256','Latent history'),('proposal_sha256','Proposed chunk')]:
        value=first(comp['replans']['first_difference_by_environment'][key]);lines.append(f'{label}: '+('none' if value is None else str(value)))
    lines+=['',f"Recorded global steps: {comp['world_steps'][0]} / {comp['world_steps'][1]}",f"Task-outcome flips: {len(comp['outcome_flip_indices'])}"]
    ax.text(0,1,'\n'.join(lines),va='top',linespacing=1.65)
    fig.text(.05,.035,'Exact comparisons use full-precision numeric traces and jointly executed shared steps. Stop-length differences remain explicit.\nCurves use a symmetric log scale near zero. State magnitudes combine components with different units; these are diagnostic values.',fontsize=9,color='#475569')
    figure=exp/'figures/full_replay_results.png';fig.savefig(figure,dpi=160);plt.close(fig)
    # Per-environment onset map: blank/equal is different from action-index zero.
    columns=[('policy_input_hashes','Raw image'),('latent_history_sha256','Latent history'),('proposal_sha256','Proposed chunk'),('actions','Executed action'),('post_states','Post-action state')]
    matrix=np.full((20,5),np.nan)
    for j,(key,label) in enumerate(columns):
        vals=comp['replans']['first_difference_by_environment'][key] if key in comp['replans']['first_difference_by_environment'] else comp['channels'][key]['first_step_by_environment']
        for i,value in enumerate(vals):
            if value is not None:matrix[i,j]=value
    fig,ax=plt.subplots(figsize=(9,9));palette=plt.get_cmap('Blues').copy();palette.set_bad('#f1f5f9')
    ax.imshow(matrix,cmap=palette,vmin=0,vmax=max(comp['world_steps']),aspect='auto')
    ax.set_xticks(range(5),[c[1] for c in columns]);ax.set_yticks(range(20),[f"{r['index']+1} · {r['episode']}" for r in rows]);ax.tick_params(axis='x',labeltop=True,labelbottom=False,top=True,bottom=False)
    for i in range(20):
        for j in range(5):ax.text(j,i,'=' if np.isnan(matrix[i,j]) else str(int(matrix[i,j])),ha='center',va='center',fontsize=9,color=('white' if not np.isnan(matrix[i,j]) and matrix[i,j]>max(comp['world_steps'])*.6 else '#172033'))
    ax.set_title('First trace mismatch per start · action index',loc='left',pad=45,fontweight='bold');fig.text(.02,.02,'= No observed difference on jointly executed shared steps. Hash comparisons use matching replan calls.\nThis map describes first mismatches, not causes. Native success vectors are kept separately.',fontsize=9,color='#475569')
    fig.subplots_adjust(left=.3,right=.98,top=.87,bottom=.09);onsets=exp/'figures/full_replay_onsets.png';fig.savefig(onsets,dpi=160);plt.close(fig)
    # All native videos are retained and hashed; derived crops stay outside Git.
    for repeat,o in enumerate(outs):
        for env in range(20):
            name=f'env_{env}.mp4';original=out/f'videos/{repeat}/{name}';original.parent.mkdir(parents=True,exist_ok=True)
            remote=str(Path(o['native_video_dir'])/name).removeprefix('/vol/lewam')
            if not original.exists():
                previous=ROOT.parent/'artifacts/fine_tuning_inference/videos/0'/name
                if previous.exists() and file_sha256(previous)==o['video_manifest'][name]['sha256']:
                    shutil.copyfile(previous,original)
                else:original.write_bytes(b''.join(volume.read_file(remote)))
            assert file_sha256(original)==o['video_manifest'][name]['sha256']
            cropped=out/f'agent/{repeat}/{name}';cropped.parent.mkdir(parents=True,exist_ok=True)
            if not cropped.exists():subprocess.run(['ffmpeg','-v','error','-threads','1','-i',str(original),'-vf','crop=224:224:16:16','-an','-c:v','libx264','-crf','22','-preset','veryfast','-movflags','+faststart',str(cropped)],check=True)
            # Put MP4 indexing metadata before media data so local browser seeking works.
            encoded=cropped.read_bytes()
            if encoded.find(b'moov')>encoded.find(b'mdat')>=0:
                temp=cropped.with_name(cropped.stem+'.faststart.mp4')
                subprocess.run(['ffmpeg','-v','error','-y','-i',str(cropped),'-c','copy','-movflags','+faststart',str(temp)],check=True)
                temp.replace(cropped)
            video_hashes[f'{repeat}/{env}']={'native_volume_path':remote,'native_sha256':file_sha256(original),'agent_sha256':file_sha256(cropped),'crop_xywh':[16,16,224,224]}
    # Select the earliest observed per-environment trace mismatch for a diagnostic preview.
    event=next((e for e in events if e['environment'] is not None),None)
    selected_env=event['environment'] if event else 0;center=event['step'] if event else 0
    start=max(0,center-15);frames=[]
    for repeat in [0,1]:
        clip=out/f'agent/{repeat}/env_{selected_env}.mp4'
        raw=subprocess.check_output(['ffmpeg','-v','error','-i',str(clip),'-vf',f"select=between(n\\,{start}\\,{start+59})",'-vsync','0','-frames:v','60','-f','rawvideo','-pix_fmt','rgb24','pipe:1'])
        frames.append(np.frombuffer(raw,np.uint8).reshape(-1,224,224,3))
    animated=[]
    for frame in range(0,min(map(len,frames)),2):
        canvas=Image.new('RGB',(448,248),'white');draw=ImageDraw.Draw(canvas)
        for repeat in [0,1]:
            canvas.paste(Image.fromarray(frames[repeat][frame]),(repeat*224,24));draw.text((repeat*224+5,5),f"Replay {repeat+1} | {'success' if rows[selected_env]['flags'][repeat] else 'failure'}",fill='#172033')
        animated.append(canvas)
    preview=exp/'figures/full_replay_inference.gif';animated[0].save(preview,save_all=True,append_images=animated[1:],duration=134,loop=0)
    payload={'scores':comp['successes'],'finding':finding,'rows':rows,'checkpoint_sha256':comp['checkpoint_sha256'],'videos':video_hashes,'gpu_identities':comp['gpu_identities']}
    atomic_json(out/'data.json',payload);(out/'data.js').write_text('window.FULL_REPLAY_DATA='+json.dumps(payload)+';\n');(out/'index.html').write_text((ROOT/'scripts/rich/full_replay_viewer.html').read_text())
    historical=comp['historical_references']
    historical_table='\n'.join(f"| {('Earlier reference' if name=='earlier_16_of_20' else 'Staged-study reference')} | {entry['successes']}/20 | {entry['byte_identical_native_videos_by_new_replay'][0]}/20 | {entry['byte_identical_native_videos_by_new_replay'][1]}/20 |" for name,entry in historical.items())
    trace_files_equal=len(set(comp['trace_sha256']))==1 and len(set(comp['replans_sha256']))==1
    gpu_uuids=[identity.split(',')[0].strip() for identity in comp['gpu_identities']]
    identity_note=("The two complete numeric trace files and per-replan hash streams are byte-identical" if trace_files_equal else "The saved numeric or per-replan traces differ")
    identity_note += (" across distinct physical GPUs. " if len(set(gpu_uuids))==2 else ". ")
    if historical['earlier_16_of_20']['byte_identical_native_videos_by_new_replay']==[20,20]:
        identity_note += "Both new sets of twenty native videos also match the earlier 16/20 recordings byte for byte. "
    if not any(historical['staged_reference_13_of_20']['flags_match_new_replays']):
        identity_note += "Neither new run reproduced the historical 13/20 success vector. "
    identity_note += "The cause of that historical run remains unresolved; full historical action/state traces were not recorded. These measurements do not establish a correction to the earlier run."
    table='\n'.join(f"| {i+1} | {score}/20 | {comp['world_steps'][i]} | `{comp['gpu_identities'][i]}` |" for i,score in enumerate(comp['successes']))
    report=f'''# Full-trajectory frozen-policy replay

**Measured diagnostic counts:** replay 1 **{comp['successes'][0]}/20**, replay 2 **{comp['successes'][1]}/20**.
{finding}

The historical reference scores **16/20** and **13/20** remain preserved. These two
instrumented repeats evaluate the same frozen policy, not a newly trained candidate.
They do not replace the staged comparison (frozen 13/20, ordinary 11/20, staged 12/20).

{identity_note}

![Complete measured replay comparison]({figure.relative_to(exp)})

| Diagnostic replay | Complete task success | Global actions recorded | Actual GPU UUID, name, driver |
|---|---:|---:|---|
{table}

These are twenty shared familiar starts, not forty independent tasks. The source
policy already saw the released demonstration pool. No training, checkpoint selection,
sealed-test evaluation, retries of valid outcomes, or final four-arm study occurred.

## Match to existing historical recordings

| Preserved historical reference | Original task success | Native MP4 bytes identical to replay 1 | Identical to replay 2 |
|---|---:|---:|---:|
{historical_table}

These counts compare the complete recorded MP4 file hashes, not sampled frames.
A byte-identical video reproduces that recording exactly; it is not a serialization
of every hidden simulator variable. Historical inputs did not include full action
traces, so numerical ordering can be compared between the two new runs only.
No historical recording or outcome is discarded based on this comparison.

## Comparison by start

![First mismatch by start]({onsets.relative_to(exp)})

The first events are preserved in [the numerical comparison]({ev.relative_to(exp)}/comparison.json).
Pre-action and post-action state are distinct. Comparisons use the intersection of
actual execution masks on shared steps, while all emitted actions, each stop length,
and masks are also reported separately. An '=' cell means no recorded difference;
it is not a claim that an unrecorded tail was compared. Controller fields and hidden
arrays are selected fields, not a complete serialization of every internal variable.

Each replan records its environment membership, latent-history hashes, normalized
proposals and flow-generator state before and after sampling. The native policy uses
one generator across the batch. After one start ends, later draws for other starts
can depend on batch membership; nominally equal flow seeds are not a guarantee of
matching per-start noise. The diagnostic preserves that native behavior.

First divergence establishes event ordering in these recordings, not a causal proof
or a demonstrated fix for the earlier three task-outcome flips. Read/copy/GPU-sync
instrumentation can affect timing and is identical in both new runs. GPU identities,
CPU/thread and backend settings are recorded, rather than assumed identical.

## Inspect actual inference

[Open all forty native-recording crops](http://127.0.0.1:4177/), with paired playback,
start selection, task flags and the first executed-action mismatch for each start.
Native originals and every derived crop are hashed; clips/models remain outside Git.

![Paired actual inference]({preview.relative_to(exp)})

This diagnostic preview uses start **{selected_env+1}**, recorded frames **{start}–{start+2*(len(animated)-1)}**,
selected around the earliest observed per-environment numerical mismatch, or the first
manifest start if none was observed. Recorded frame 0 follows action 0. Playback is
7.5 fps, sampling every second native frame. Videos are lossy and do not establish raw-observation or physics differences.

## Evidence and limits

- [Declared scope](FULL_REPLAY_RUN.md), [executed source hashes]({ev.parent.relative_to(exp)}/source_manifest.json),
  [complete comparison and first events]({ev.relative_to(exp)}/comparison.json).
- Original policy SHA-256: `{comp['checkpoint_sha256']}`; trace hashes `{comp['trace_sha256'][0]}`
  and `{comp['trace_sha256'][1]}`. Per-replan hashes and exact runtime sources are in each outcome.
- Full numeric/replan traces and native videos persist on Modal Volume
  `lewam-rich-supervision-storage`, `/results/rich_supervision/modal/{args.run_id}/full_replay/`.
  Local bulk traces: `{comp['local_bulk_directory']}`; local viewer: `{out}`.
- [Combined requested-function compute proxy]({ev.relative_to(exp)}/total_compute_estimate.json): **${total_cost:.2f}**,
  not an invoice; startup/build, storage and egress excluded. RLM resources and ledgers remain separate.
- Two full instrumented repeats are a bounded engineering check. Agreement here
  would not prove universal determinism; disagreement alone would not identify the
  responsible kernel, simulator variable or RNG. Keep every outcome and resolve
  the trace evidence before attributing small fine-tuning score differences.
'''
    target=exp/'FULL_REPLAY_REPORT.md';target.write_text(report)
    build={'status':'passed','created_at':utc_now(),'report_sha256':file_sha256(target),'renderer_sha256':file_sha256(Path(__file__)),
        'figure_sha256':{p.name:file_sha256(p) for p in [figure,onsets,preview]},'viewer_hashes':{name:file_sha256(out/name) for name in ['index.html','data.json','data.js']},
        'videos':video_hashes,'video_count':40,'scores':comp['successes'],'shared_steps':comp['shared_world_steps'],'executed_numeric_equal':all_equal,
        'selected_preview':{'environment':selected_env,'recorded_frame_start':start,'frame_count':len(animated),'native_frame_stride':2,'playback_fps':7.5,'rule':'earliest observed numerical mismatch, else first manifest start'},'test_evaluated':False,'training':False}
    atomic_json(ev/'report_build.json',build);atomic_json(out/'manifest.json',build)
    print(json.dumps({'report':str(target),'scores':comp['successes'],'video_count':40,'first_events':events[:5]},indent=2))


if __name__=='__main__':main()
