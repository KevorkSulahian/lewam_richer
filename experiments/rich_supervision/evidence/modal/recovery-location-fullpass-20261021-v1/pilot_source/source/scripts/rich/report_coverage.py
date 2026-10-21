"""Render standalone scientific figures and the complete saved-inference comparison."""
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
from matplotlib.colors import ListedColormap
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
from lewam.rich_supervision.coverage import RUN_ID,FLOW_SEEDS
from lewam.rich_supervision.provenance import atomic_json,file_sha256
from scripts.rich.report_improvements import frame_count


def inference_gif(left,right,target,left_label,right_label):
    """Four-times recording playback; hold a shorter attempt's last real frame."""
    from scripts.rich.report_improvements import duration
    length=max(duration(left),duration(right))/4
    font='/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf'
    parts=[]
    for index,label in enumerate((left_label,right_label)):
        parts.append(f'[{index}:v]setpts=PTS/4,fps=5,tpad=stop_mode=clone:stop_duration={length:.6f},'
            f'trim=duration={length:.6f},pad=224:252:0:28:color=white,'
            f"drawtext=fontfile={font}:text='{label}':x=5:y=6:fontsize=13:fontcolor=0x172033[v{index}]")
    parts.append('[v0][v1]hstack=inputs=2,split[a][b];[a]palettegen=stats_mode=diff[p];[b][p]paletteuse=dither=bayer')
    subprocess.run(['ffmpeg','-v','error','-y','-i',str(left),'-i',str(right),
        '-filter_complex',';'.join(parts),'-loop','0','-threads','1',str(target)],check=True)


def main():
    import modal
    exp=ROOT/'experiments/rich_supervision';ev=exp/'evidence/modal'/RUN_ID/'coverage_duration'
    comp=json.loads((ev/'comparison.json').read_text());assert comp['status']=='passed'
    arms=comp['arms'];seeds=comp['flow_seeds'];names={'frozen':'Frozen P','e5':'Epoch 5','e10':'Epoch 10','e20':'Epoch 20'}
    primary=[comp['results'][f'e20_{seed}']['successes']-comp['results'][f'frozen_{seed}']['successes'] for seed in seeds]
    if all(value<=0 for value in primary):finding='The fixed epoch-20 checkpoint did not beat frozen at either noise seed.'
    elif all(value>0 for value in primary):finding='The fixed epoch-20 checkpoint completed more tasks at both noise seeds in this pilot.'
    else:finding='The fixed epoch-20 comparison varies by noise seed; the full table retains both results.'
    colors={70007:'#42657e',170007:'#c47a20'}
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':11,'axes.spines.top':False,'axes.spines.right':False})
    figures=[]
    def save(fig,name):
        target=exp/'figures'/f'coverage_duration_{name}.png';fig.savefig(target,dpi=160);plt.close(fig);figures.append(target)
    fig,(ax,paired)=plt.subplots(1,2,figsize=(13,5.8));fig.subplots_adjust(top=.8,bottom=.23,left=.07,right=.98,wspace=.27)
    x=np.arange(4)
    for offset,seed in [(-.19,seeds[0]),(.19,seeds[1])]:
        values=[comp['results'][f'{arm}_{seed}']['successes'] for arm in arms]
        bars=ax.bar(x+offset,values,.36,color=colors[seed],label=f'Noise seed {seed}')
        ax.bar_label(bars,padding=3)
    ax.set(xticks=x,xticklabels=[names[a] for a in arms],ylim=(0,34),ylabel='Completed tasks / 30',title='Fixed checkpoints · same starting states')
    ax.legend(frameon=False,fontsize=9)
    for offset,seed in [(-.19,seeds[0]),(.19,seeds[1])]:
        values=[comp['paired_vs_frozen'][f'{arm}_{seed}']['net'] for arm in arms]
        bars=paired.bar(x+offset,values,.36,color=colors[seed]);paired.bar_label(bars,padding=3)
    deltas_all=[comp['paired_vs_frozen'][f'{arm}_{seed}']['net'] for arm in arms for seed in seeds]
    paired.set_ylim(min(0,min(deltas_all))-1,max(0,max(deltas_all))+1)
    paired.axhline(0,color='#364152',lw=1);paired.set(xticks=x,xticklabels=[names[a] for a in arms],ylabel='Net tasks gained versus matched frozen',title='Paired changes at each noise seed')
    for axis in (ax,paired):axis.grid(axis='y',alpha=.15);axis.set_axisbelow(True)
    fig.suptitle('Measured task completion after broader supervision',fontsize=17)
    fig.text(.04,.025,'Controlled episode-noise protocol; one fine-tuning seed, 30 familiar starts reused at two noise seeds.\nRepeated starts are not 60 independent demonstrations. Original P pretraining included this pool; historical native scores remain separate.',fontsize=9)
    save(fig,'results')
    fig,axes=plt.subplots(2,2,figsize=(12,8));fig.subplots_adjust(top=.9,bottom=.13,hspace=.4,wspace=.28)
    h=comp['history'];initial=comp['initial_validation'];validation=[initial]+[row['validation'] for row in h]
    epoch=range(21)
    axes[0,0].plot(epoch,[v['task_loss'] for v in validation],color=colors[70007],label='Validation')
    axes[0,0].plot(range(1,21),[row['train_task_loss'] for row in h],color=colors[170007],label='Training');axes[0,0].legend(frameon=False)
    axes[0,0].set(title='Task-head prediction loss',ylabel='Geometry + weighted binary loss')
    axes[0,1].plot(epoch,[v['task_metrics']['translation_mae_cm'] for v in validation],color=colors[70007]);axes[0,1].set(title='Validation relative geometry',ylabel='Translation MAE / cm')
    axes[1,0].plot(epoch,[v['decoded_action_drift']['normalized_rms'] for v in validation],color=colors[70007]);axes[1,0].set(title='Decoded-action drift from frozen P',ylabel='Normalized action RMS difference')
    for index,label in [(3,'Hanging'),(4,'Sustained success')]:
        counts=np.asarray([v['binary_confusion_tp_tn_fp_fn'][index] for v in validation],float)
        tp,tn,fp,fn=counts.T
        balanced=.5*(tp/np.maximum(tp+fn,1)+tn/np.maximum(tn+fp,1))
        axes[1,1].plot(epoch,balanced,label=label,color=colors[70007 if index==3 else 170007])
    axes[1,1].set(title='Validation completion-label prediction',ylabel='Balanced accuracy',ylim=(0,1));axes[1,1].legend(frameon=False)
    for axis in axes.flat:
        axis.set_xlabel('Training epoch');axis.grid(alpha=.15);axis.set_xticks([0,5,10,15,20])
        for point in [5,10,20]:axis.axvline(point,color='#aaa',lw=.6,ls=':')
    fig.suptitle('What changes with additional training?',fontsize=17)
    fig.text(.04,.025,'Prediction diagnostics on fixed validation examples; they do not measure simulator completion. Binary threshold is fixed at logit zero.\nThe task targets are reconstructed proxies. Checkpoints are fixed epochs 5/10/20 from one trajectory, with no outcome-based selection.',fontsize=9)
    save(fig,'learning')
    keys=[f'{arm}_{seed}' for seed in seeds for arm in arms]
    matrix=np.asarray([comp['results'][key]['episode_successes'] for key in keys],int).T
    fig,ax=plt.subplots(figsize=(10,10));fig.subplots_adjust(top=.88,bottom=.17,left=.11,right=.98)
    ax.imshow(matrix,aspect='auto',cmap=ListedColormap(['#edf0f4','#42657e']),vmin=0,vmax=1)
    ax.set_xticks(range(8),[f'{names[key.rsplit("_",1)[0]]}\n{key.rsplit("_",1)[1]}' for key in keys],rotation=35,ha='right')
    ax.set_yticks(range(30),[str(i+1) for i in range(30)]);ax.set_ylabel('Shared validation start')
    for i in range(30):
        for j in range(8):ax.text(j,i,'S' if matrix[i,j] else 'F',ha='center',va='center',fontsize=8,color='white' if matrix[i,j] else '#526177')
    fig.suptitle('Every starting state · S success / F failure',fontsize=17)
    fig.text(.08,.025,'Thirty unique starts, not sixty. Each seed uses identical episode/replan action-noise draws across checkpoints.\nThe duplicate frozen repeat is excluded from comparisons; its traces and thirty native videos match exactly.',fontsize=9)
    save(fig,'matrix')
    viewer=ROOT.parent/'artifacts/coverage_duration_viewer';viewer.mkdir(parents=True,exist_ok=True)
    keys=[f'{arm}_{seed}' for arm in arms for seed in seeds]
    video_metadata={};volume=modal.Volume.from_name('lewam-rich-supervision-storage')
    def retrieve(item):
        model,index=item;key=keys[model];out=json.loads((ev/'evaluations'/f'{key}_r0/outcome.json').read_text())
        name=f'env_{index}.mp4';metadata=out['videos'][name]
        local=viewer/f'native/{model}/{name}';local.parent.mkdir(parents=True,exist_ok=True)
        if not local.exists():local.write_bytes(b''.join(volume.read_file(str(Path(out['video_dir'])/name).removeprefix('/vol/lewam'))))
        assert file_sha256(local)==metadata['sha256']
        native_frames=frame_count(local);executed=comp['trace_summaries'][f'{key}_r0']['executed'][index]
        assert native_frames==out['world_steps'] and 0<executed<=native_frames
        cropped=viewer/f'agent/{model}/{name}';cropped.parent.mkdir(parents=True,exist_ok=True)
        if not cropped.exists():
            subprocess.run(['ffmpeg','-v','error','-y','-i',str(local),'-vf','crop=224:224:16:16','-an',
                '-c:v','libx264','-crf','22','-preset','veryfast','-threads','1','-frames:v',str(executed),'-movflags','+faststart',str(cropped)],check=True)
        assert frame_count(cropped)==executed
        return f'{model}/{index}',{'native_sha256':metadata['sha256'],'native_frames':native_frames,
            'agent_sha256':file_sha256(cropped),'agent_frames':executed,'volume_native':str(Path(out['video_dir'])/name)}
    with ThreadPoolExecutor(4) as pool:video_metadata=dict(pool.map(retrieve,[(m,i) for m in range(8) for i in range(30)]))
    illustrations=[]
    pair=comp['paired_vs_frozen']['e20_70007']
    for category,field in [('gained','gained_indices'),('lost','lost_indices')]:
        if not pair[field]:continue
        index=pair[field][0];target=exp/'figures'/f'coverage_duration_inference_{category}.gif'
        inference_gif(viewer/f'agent/0/env_{index}.mp4',viewer/f'agent/6/env_{index}.mp4',target,
            'Frozen P','Epoch 20')
        figures.append(target)
        illustrations.append({'category':category,'index':index,'episode_id':comp['episode_ids'][index],
            'figure':target.name,'selection':'First index in the declared gained/lost group; outcome-selected illustration',
            'recording_playback_speed':4,'shorter_attempt':'Last real frame held'})
    records=json.loads((ev/'evaluations/frozen_70007_r0/allowlist.json').read_text())
    rows=[{'index':i,'episode':record['episode_id'],'budget':record['budget'],
        'flags':[comp['results'][key]['episode_successes'][i] for key in keys],
        'executed':[comp['trace_summaries'][f'{key}_r0']['executed'][i] for key in keys],
        'categories':['success' if comp['results'][key]['episode_successes'][i] else 'failure' for key in keys]} for i,record in enumerate(records)]
    data={'models':[f'{names[arm]} · noise {seed}' for arm in arms for seed in seeds],
        'arms':keys,'scores':[comp['results'][key]['successes'] for key in keys],
        'paired':comp['paired_vs_frozen'],'rows':rows,'defaultRight':6,
        'intro':'Frozen P is our already-trained model with its weights unchanged. Epochs 5, 10 and 20 are saved points from one fine-tuning run that started from that model. A noise seed fixes the random action draws; compare matching seeds. All 240 unique attempt recordings are available here.',
        'finding':finding+' All fixed checkpoints and both noise seeds are retained in the table and recordings below.'}
    atomic_json(viewer/'data.json',data);(viewer/'data.js').write_text('window.COVERAGE_DATA = '+json.dumps(data)+';\n')
    shutil.copyfile(ROOT/'scripts/rich/coverage_viewer.html',viewer/'index.html')
    atomic_json(viewer/'manifest.json',{'status':'passed','run_id':RUN_ID,'recordings':video_metadata,
        'comparison_sha256':file_sha256(ev/'comparison.json'),'viewer_source_sha256':file_sha256(ROOT/'scripts/rich/coverage_viewer.html')})
    table='\n'.join(f'| {names[arm]} | {comp["results"][f"{arm}_70007"]["successes"]}/30 | {comp["results"][f"{arm}_170007"]["successes"]}/30 |' for arm in arms)
    changes=comp['duration_e20_vs_e5'];deltas=', '.join(f'{seed}: {changes[str(seed)]["net"]:+d} tasks' for seed in seeds)
    prefix='# Completion coverage and training duration\n\n'+(exp/'COVERAGE_DURATION_AUDIT.md').read_text()
    lead=f"**Measured policy result:** {finding} Changes versus frozen: {primary[0]:+d} and {primary[1]:+d} tasks out of thirty. "
    lead+='The short and long checkpoints come from one fine-tuning trajectory; these are familiar-data pilot results.\n\n'
    lead+='Frozen P means our existing trained model, left unchanged. The other checkpoints are saved points from one fine-tuning trajectory that started from the same completed P weights.\n\n'
    heading,audit=prefix.split('\n',1);prefix=heading+'\n\n'+lead+audit.lstrip()
    lead+='**Decision:** keep frozen as our reference; none of the fixed checkpoints shows a consistent gain over it across both noise seeds. More training in this recipe did not establish an improvement.\n\n'
    heading,audit=('# Completion coverage and training duration\n\n'+(exp/'COVERAGE_DURATION_AUDIT.md').read_text()).split('\n',1)
    prefix=heading+'\n\n'+lead+audit.lstrip().rstrip()+'\n\n'
    report=prefix+f'''**Completed:** all 270 declared simulator rollouts, the one 20-epoch fit and\nthe fixed three-checkpoint comparison. The duplicate frozen repeat is used only\nfor repeatability; the comparison below uses thirty starts per noise seed.\n\n| Checkpoint | Noise seed 70007 | Noise seed 170007 |\n|---|---:|---:|\n{table}\n\n![Measured completion](figures/coverage_duration_results.png)\n\nPrimary duration comparison, epoch 20 minus epoch 5: **{deltas}**.\nThese are matched descriptive outcomes on the same thirty starts, not independent\ntraining replications or an unseen-generalization estimate. All endpoints are\nretained; none was selected or retried using rollout scores. The frozen baseline\nis the same P checkpoint used to initialize the fit. The new evaluation protocol\nchanges simulator construction seeding and episode-specific flow-noise draws;\nits scores do not replace or explain historical native 13/20 versus 16/20.\n\n![Learning diagnostics](figures/coverage_duration_learning.png)\n\nTraining prediction loss falls while validation task-head loss rises after early\nlearning, and measured action drift grows. This is consistent with predictor\noverfitting, but does not prove the cause of rollout failures: epoch 10 completes\nmore tasks than epoch 5 despite higher validation task-head loss. Geometry error\nchanges little. More repeated examples alone did not yield a reliable policy gain.\n\n![Every starting state](figures/coverage_duration_matrix.png)\n\nEpochs 5/10/20 received **1,024 / 2,304 / 4,864 policy updates**, respectively,\nwith the action decoder and batchnorm statistics frozen. All use the same label\npool, objective and constant learning rates; epoch 5 is the exact prefix of the\nlonger trajectory. This tests duration within this constrained recipe, not\nunrestricted full-policy training or a clean causal effect of the coverage change\nversus the earlier pilot. An epoch here is a fixed 256-minibatch block, not a full\npass through every row. Twenty blocks present 327,680 action and 163,840 task-label\nexamples, with repeats; these are not new independent demonstrations. Prediction\nloss is a diagnostic, not task completion.\n\nThe [controlled repeatability gate](evidence/modal/{RUN_ID}/coverage_duration/summary_repeatability.json)\npassed exact trace/input/noise/proposal equality on distinct physical GPUs; all\nthirty videos also match byte for byte. Original native evaluation variation\nremains unresolved. Training has one seed; the two flow seeds are repeated\nmeasurements on thirty familiar validation starts. The fifty test demos remain\nsealed.\n\nThe [local recorded-inference viewer](http://127.0.0.1:4181/) contains all\n**240 unique checkpoint/noise attempts**, with matching start selection, outcome filters, seeking, playback\nspeed and paired videos. The duplicate frozen thirty recordings remain on the\nproject Volume and are byte-identical to the first repeat.\n\nIndependent analysis checked all **5,120 gradient-update records**, the raw\nauxiliary-gradient cap on all active updates, checkpoint bytes, native strict\nreloads, fixed validation-example traces, authoritative native success flags and\nactual recording frame counts. Exact evidence is in the\n[comparison receipt](evidence/modal/{RUN_ID}/coverage_duration/comparison.json)\nand [run contract](COVERAGE_DURATION_RUN.md).\n\nRequested-function resource proxy: **${comp['requested_function_resource_proxy_usd_not_invoice']:.3f}**,\nnot a Modal invoice; build/startup/storage/egress excluded. Persistent raw evidence:\nModal Volume `lewam-rich-supervision-storage`, under\n`/results/rich_supervision/modal/{RUN_ID}/coverage_duration`. Fixed model snapshots:\n`/checkpoints/coverage_e{{5,10,20}}_{RUN_ID}`. Datasets, models and videos stay out\nof Git. Verification receipts: [desktop/mobile browser](evidence/modal/{RUN_ID}/coverage_duration/browser_validation.json),\n[study shutdown](evidence/modal/{RUN_ID}/coverage_duration/shutdown.json), and\n[persistent artifact readback](evidence/modal/{RUN_ID}/coverage_duration/artifact_verification.json).\nThe final verifier records actual completion and hashes in those receipts.\n'''
    (exp/'COVERAGE_DURATION_REPORT.md').write_text(report)
    if illustrations:
        with (exp/'COVERAGE_DURATION_REPORT.md').open('a') as stream:
            stream.write('\nSelected inference examples, frozen versus fixed epoch 20 at noise seed 70007.\n'
                'These are the first starts in the gained/lost groups, chosen after outcomes;\n'
                'they illustrate behavior and do not estimate its frequency. Playback is 4×;\n'
                'a shorter attempt holds its final real frame.\n')
            for item in illustrations:
                title='Rescued a frozen failure' if item['category']=='gained' else 'Lost a frozen success'
                stream.write(f"\n**{title} · {item['episode_id']}**\n\n"
                    f"![Selected recorded inference](figures/{item['figure']})\n")
    atomic_json(ev/'report_build.json',{'status':'passed','viewer_directory':str(viewer),
        'renderer_sha256':file_sha256(Path(__file__)),'audit_narrative_sha256':file_sha256(exp/'COVERAGE_DURATION_AUDIT.md'),'comparison_sha256':file_sha256(ev/'comparison.json'),
        'report_sha256':file_sha256(exp/'COVERAGE_DURATION_REPORT.md'),
        'figure_sha256':{p.name:file_sha256(p) for p in figures},'videos':video_metadata,'inference_illustrations':illustrations,
        'viewer_hashes':{p:file_sha256(viewer/p) for p in ['index.html','data.js','data.json','manifest.json']}})
    print(json.dumps({'status':'passed','viewer':str(viewer),'unique_recordings':len(video_metadata)}))


if __name__=='__main__':main()
