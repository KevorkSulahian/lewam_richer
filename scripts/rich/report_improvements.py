"""Export scientific result figures and a source-backed recorded-inference viewer."""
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
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
from lewam.rich_supervision.improvements import RUN_ID,BLENDS,FITS
from lewam.rich_supervision.provenance import atomic_json,file_sha256,utc_now
LABEL={'frozen':'Frozen P','staged':'Previous supervised','blend25':'Blend · 25% supervised','blend50':'Blend · 50% supervised',
       'blend75':'Blend · 75% supervised','recipe':'Matched recipe control','anchored':'Action-preserving fit','task':'Action + task supervision'}
SHORT={'frozen':'Frozen','staged':'Previous FT','blend25':'Blend 25%','blend50':'Blend 50%','blend75':'Blend 75%',
       'recipe':'Recipe','anchored':'Anchored','task':'Task'}
COLOR={'frozen':'#64748b','staged':'#64748b','blend25':'#0072b2','blend50':'#0072b2','blend75':'#0072b2',
       'recipe':'#b45309','anchored':'#009e73','task':'#7e57a8'}


def frame_count(path):
    result=json.loads(subprocess.check_output(['ffprobe','-v','error','-select_streams','v:0',
        '-show_entries','stream=nb_frames','-of','json',str(path)],text=True))
    return int(result['streams'][0]['nb_frames'])


def duration(path):
    return float(subprocess.check_output(['ffprobe','-v','error','-show_entries','format=duration',
        '-of','default=noprint_wrappers=1:nokey=1',str(path)],text=True).strip())


def main():
    import modal
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--phase',choices=['blends','all'],default='all')
    args=parser.parse_args();exp=ROOT/'experiments/rich_supervision';ev=exp/'evidence/modal'/RUN_ID/'improvements'
    comp_path=ev/f'comparison_{args.phase}.json';comp=json.loads(comp_path.read_text());assert comp['status']=='passed'
    arms=comp['arms'];labels=[LABEL[a] for a in arms];scores=[comp['successes'][a] for a in arms]
    viewer=ROOT.parent/'artifacts'/f'improvement_{args.phase}_viewer';viewer.mkdir(parents=True,exist_ok=True)
    flags=[comp['episode_successes'][a] for a in arms];paired=comp['paired_vs_frozen'];figures=[]
    def save(fig,name):
        path=exp/'figures'/f'improvements_{args.phase}_{name}.png';fig.savefig(path,dpi=160);plt.close(fig);figures.append(path)
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':11,'axes.spines.top':False,'axes.spines.right':False})
    fig,(ax,matrix)=plt.subplots(1,2,figsize=(15,9),gridspec_kw={'width_ratios':[1.05,1.]})
    fig.subplots_adjust(top=.85,bottom=.16,left=.21,right=.98,wspace=.55)
    y=np.arange(len(arms));ax.barh(y,scores,color=[COLOR[a] for a in arms],height=.6)
    for i,score in enumerate(scores):ax.text(score+.25,i,f'{score}/20 · {score*5}%',va='center',fontsize=10)
    ax.axvline(scores[0],color='#475569',ls='--',lw=1,alpha=.7)
    ax.axvline(16,color='#475569',ls=':',lw=1,alpha=.55)
    ax.set(yticks=y,yticklabels=labels,xlim=(0,23),xticks=range(0,21,5),xlabel='Native complete-task successes / 20')
    ax.invert_yaxis();ax.grid(axis='x',alpha=.15);ax.set_axisbelow(True)
    data=np.asarray(flags,dtype=int).T;matrix.imshow(data,aspect='auto',cmap=ListedColormap(['#e8edf3','#0072b2']),vmin=0,vmax=1)
    matrix.set_xticks(range(len(arms)),[SHORT[a] for a in arms],rotation=45,ha='right',fontsize=10)
    matrix.set_yticks(range(20),[str(i+1) for i in range(20)],fontsize=9);matrix.set_ylabel('Shared validation start')
    matrix.set_title('Every start · S success / F failure',loc='left',fontsize=12)
    for i in range(20):
        for j in range(len(arms)):matrix.text(j,i,'S' if data[i,j] else 'F',ha='center',va='center',color='white' if data[i,j] else '#475569',fontsize=8)
    fig.suptitle('Three routes to improving LeWAM' if args.phase=='all' else 'Does blending preserve useful behavior?',x=.05,ha='left',fontsize=20,fontweight='bold')
    fig.text(.05,.9,f'Measured · {len(arms)*20} native rollouts on 20 familiar starts · fresh frozen and previous-supervised endpoints',fontsize=11)
    fig.text(.05,.035,'Single fit seed; familiar starts, with original-P pretraining exposure. Dashed: fresh frozen; dotted: retained frozen 16/20.\nExploratory comparison; no unseen-generalization or statistical-significance claim. Historical evaluation variation is retained.',fontsize=10,color='#475569')
    save(fig,'results')
    fig,(ax,st)=plt.subplots(1,2,figsize=(15,8));fig.subplots_adjust(top=.83,bottom=.23,left=.22,right=.98,wspace=.62)
    gained=[0 if a=='frozen' else paired[a]['gained'] for a in arms];lost=[0 if a=='frozen' else paired[a]['lost'] for a in arms]
    ax.barh(y,-np.asarray(lost),color='#b45309',height=.65,label='Lost frozen success');ax.barh(y,gained,color='#0072b2',height=.65,label='Rescued frozen failure')
    for i,(g,l) in enumerate(zip(gained,lost)):
        if g:ax.text(g+.1,i,f'+{g}',va='center')
        if l:ax.text(-l-.1,i,f'−{l}',va='center',ha='right')
    ax.axvline(0,color='#475569',lw=1);ax.set(yticks=y,yticklabels=labels,xlabel='Paired changes versus frozen',xlim=(-max(2,max(lost)+1),max(2,max(gained)+1)));ax.invert_yaxis()
    ax.legend(loc='upper left',bbox_to_anchor=(-.1,-.14),fontsize=9,frameon=False)
    left=np.zeros(len(arms))
    for category,label,color,hatch in [('never_assembled','Never assembled','#b45309',''),('assembly_lost','Assembly lost at end','#d9b66f','//'),('hanging_incomplete','Hanging incomplete','#0072b2','..')]:
        values=[comp['failure_categories'][a][category] for a in arms]
        st.barh(y,values,left=left,color=color,hatch=hatch,edgecolor='white',label=label)
        for i,v in enumerate(values):
            if v:st.text(left[i]+v/2,i,str(v),ha='center',va='center',color='#172033',
                bbox={'facecolor':'white','edgecolor':'none','alpha':.9,'pad':1})
        left+=values
    st.set(yticks=y,yticklabels=[SHORT[a] for a in arms],xlabel='Failed starts / 20',title='Reconstructed failure stages',xlim=(0,max(5,int(left.max())+1)));st.invert_yaxis()
    st.legend(loc='upper left',bbox_to_anchor=(0,-.14),fontsize=9,frameon=False)
    fig.suptitle('Which attempts improve, and where failures remain',x=.05,ha='left',fontsize=19,fontweight='bold')
    fig.text(.05,.025,'Stage predicates are retrospective reconstructions from saved states. Contact is a bilateral-finger proxy.\nNative success flags remain authoritative; a reconstructed failure stage does not establish its cause.',fontsize=10,color='#475569')
    save(fig,'paired_stages')
    variation=comp.get('frozen_historical_variation')
    if variation:
        fig,ax=plt.subplots(figsize=(12,5.5));fig.subplots_adjust(top=.8,bottom=.24,left=.1,right=.97)
        delta=np.asarray(variation['post_state_max_difference_per_step'])
        ax.semilogy(np.arange(len(delta)),np.maximum(delta,1e-18),color='#b45309',lw=1.5)
        prefix=variation['identical_action_prefix_steps'];ax.axvline(prefix,color='#0072b2',ls='--',label=f'First changed action · index {prefix}')
        ax.set(xlabel='Global post-action step index',ylabel='Largest absolute state difference',title='Same frozen checkpoint: earlier 16/20 versus fresh 13/20');ax.legend(frameon=False);ax.grid(alpha=.15)
        fig.suptitle('Evaluation variation starts inside the simulator trace',x=.05,ha='left',fontsize=19,fontweight='bold')
        fig.text(.05,.025,f"All {variation['initial_fields']} recorded initial fields match; first post-step difference is {variation['post_state_max_difference_step_0']:.2e}.\nState coordinates have mixed units; this is a diagnostic maximum, not a physical error metric. The cause is not established.",fontsize=10,color='#475569')
        save(fig,'variation')
    if args.phase=='all':
        fits={r['arm']:r for r in comp['training']['outcomes']};fig,axes=plt.subplots(1,3,figsize=(15,5.5))
        fig.subplots_adjust(top=.78,bottom=.22,left=.07,right=.98,wspace=.3)
        for arm in FITS:
            initial=json.loads((ev/'training'/arm/'initial_validation.json').read_text());series=[initial]+[r['validation'] for r in fits[arm]['history']]
            for ax,key,title in zip(axes,['drift','translation','box'],['Decoded action drift from frozen','Relative translation error','Tool-box localization']):
                values=[v['decoded_action_drift']['normalized_rms'] if key=='drift' else v['task_metrics']['translation_mae_cm'] if key=='translation' else v['box_iou'] for v in series]
                ax.plot(range(6),values,marker='o',color=COLOR[arm],label=SHORT[arm]);ax.set(xlabel='Epoch (fixed final = 5)',title=title,xticks=range(6));ax.grid(alpha=.15)
        axes[0].set_ylabel('Normalized action RMS difference');axes[1].set_ylabel('Mean absolute error / cm');axes[2].set_ylabel('Mean intersection over union');axes[2].set_ylim(0,1)
        axes[0].legend(frameon=False,fontsize=10);fig.suptitle('Did the intended training mechanisms learn?',x=.05,ha='left',fontsize=19,fontweight='bold')
        fig.text(.05,.025,'Measured on fixed validation histories/labels. Action drift uses the full native action decoder with identical noise.\nLower prediction losses or action drift do not establish higher simulator task success. Task labels are reconstructed training targets.',fontsize=9,color='#475569')
        save(fig,'learning')
        label=comp['task_labels'];fig,ax=plt.subplots(figsize=(12,5.8));fig.subplots_adjust(top=.8,bottom=.23,left=.08,right=.98)
        names=['Frame contact','Tool contact','Assembled','Tool hanging','3-frame success\n(excluded from loss)'];x=np.arange(5)
        for offset,partition,color in [(-.19,'train','#0072b2'),(.19,'validation','#d55e00')]:
            n=2385 if partition=='train' else 299;counts=np.array(label['positive_counts'][partition]);bars=ax.bar(x+offset,100*counts/n,.36,label=f'{partition} · n={n}',color=color)
            ax.bar_label(bars,[str(int(c)) for c in counts],padding=3,fontsize=9)
        ax.set(xticks=x,xticklabels=names,ylabel='Positive reconstructed labels / %',ylim=(0,112));ax.legend(frameon=False)
        fig.suptitle('Task-label coverage before training',x=.06,ha='left',fontsize=19,fontweight='bold');fig.text(.06,.025,'Bar labels are positive counts; partition sizes are in the legend. Class weights use training counts only.\nTest labels were never generated. Contact and persistence are state-reconstruction proxies.',fontsize=9,color='#475569')
        save(fig,'label_coverage')
    rows=[{'index':i,'episode':r['episode_id'],'budget':2*r['goal_offset'],'flags':[v[i] for v in flags],
        'executed':[comp['executed'][a][i] for a in arms],'categories':[comp['stages'][a]['records'][i]['failure_category'] for a in arms]} for i,r in enumerate(comp['episodes'])]
    outcomes={a:json.loads((ev/'evaluations'/a/'outcome.json').read_text()) for a in arms};volume=modal.Volume.from_name('lewam-rich-supervision-storage')
    def retrieve_video(pair):
        model,index=pair;arm=arms[model];outcome=outcomes[arm];name=f'env_{index}.mp4';expected=outcome['video_manifest'][name]['sha256']
        original=viewer/f'videos/{model}/{name}';original.parent.mkdir(parents=True,exist_ok=True)
        remote=str(Path(outcome['native_video_dir'])/name).removeprefix('/vol/lewam')
        if not original.exists():original.write_bytes(b''.join(volume.read_file(remote)))
        assert file_sha256(original)==expected
        native_frames=frame_count(original);executed=comp['executed'][arm][index]
        assert native_frames==comp['world_steps'][arm] and executed<=native_frames
        cropped=viewer/f'agent/{model}/{name}';cropped.parent.mkdir(parents=True,exist_ok=True)
        if not cropped.exists() or frame_count(cropped)!=executed:
            subprocess.run(['ffmpeg','-v','error','-y','-i',str(original),'-vf','crop=224:224:16:16','-an',
                '-c:v','libx264','-crf','22','-preset','veryfast','-threads','1','-frames:v',str(executed),'-movflags','+faststart',str(cropped)],check=True)
        assert frame_count(cropped)==executed
        return f'{model}/{index}',{'native_volume_path':remote,'native_sha256':expected,'agent_sha256':file_sha256(cropped),
            'native_frames':native_frames,'agent_frames':executed,'crop_xywh':[16,16,224,224],
            'trim':'Only executed post-action frames; removes native batch idle tail.'}
    with ThreadPoolExecutor(4) as pool:videos=dict(pool.map(retrieve_video,[(m,i) for m in range(len(arms)) for i in range(20)]))
    best_index=max((i for i,a in enumerate(arms) if a in (*BLENDS,*FITS)),key=lambda i:scores[i]);best_arm=arms[best_index]
    best=scores[best_index];finding=(f'The highest observed new candidate scored {best}/20 versus frozen {scores[0]}/20. '
        +('A validation gain was observed; independent confirmation is pending.' if best>scores[0] else 'No candidate exceeded frozen in this comparison.'))
    if variation:
        finding=f'Best new candidate: {best}/20. Fresh frozen: {scores[0]}/20; retained frozen replay: 16/20. '+(
            'No new candidate exceeded the retained frozen score; a robust gain is not established.' if best<=16
            else 'A higher validation score was observed; independent confirmation remains pending.')
    intro=('Compare actual inference from the frozen policy, the previous supervised policy, and three fixed weight blends. '
        'Action-preserving and task-supervised fits are pending.' if args.phase=='blends' else
        'Compare actual inference from weight blending, action-preserving fine-tuning, and task-specific supervision.')
    intro+=' All policies face the same twenty familiar validation starts. The fifty-start test remains sealed.'
    payload={'arms':arms,'models':labels,'scores':scores,'finding':finding,'rows':rows,'paired':paired,'videos':videos,'defaultRight':best_index,
        'intro':intro,'phase':args.phase,'limitations':comp['limits'],'test_evaluated':False,'comparison_sha256':file_sha256(comp_path)}
    atomic_json(viewer/'data.json',payload);(viewer/'data.js').write_text('window.IMPROVEMENT_DATA='+json.dumps(payload)+';\n')
    shutil.copyfile(ROOT/'scripts/rich/improvements_viewer.html',viewer/'index.html')
    selected=[]
    for predicate in [lambda r:not r['flags'][0] and r['flags'][best_index],lambda r:r['flags'][0] and not r['flags'][best_index]]:
        row=next((r for r in rows if predicate(r)),None)
        if row is not None:selected.append(row['index'])
    if not selected:selected=[next((r['index'] for r in rows if not r['flags'][0]),0)]
    gifs=[]
    for index in selected:
        path=exp/f'figures/improvements_{args.phase}_inference_{index}.gif';filters=[];command=['ffmpeg','-v','error','-y']
        total=max(duration(viewer/f'agent/{m}/env_{index}.mp4') for m in [0,best_index])/8
        for n,m in enumerate([0,best_index]):
            command+=['-i',str(viewer/f'agent/{m}/env_{index}.mp4')]
            text=SHORT[arms[m]]+' | '+('success' if flags[m][index] else 'failure')
            filters.append(f"[{n}:v]setpts=PTS/8,tpad=stop_mode=clone:stop_duration=120,trim=duration={total},fps=3,scale=180:180,pad=180:204:0:24:color=white,drawtext=text='{text}':expansion=none:x=4:y=5:fontsize=12:fontcolor=black[v{n}]")
        filters.append('[v0][v1]hstack=inputs=2:shortest=1,split[a][b];[a]palettegen=max_colors=64[p];[b][p]paletteuse=dither=bayer')
        subprocess.run(command+['-filter_complex',';'.join(filters),str(path)],check=True);gifs.append(path);figures.append(path)
    def table_row(a):
        p=paired.get(a);change='Reference' if p is None else f"+{p['gained']} gained / −{p['lost']} lost"
        sensitivity=comp.get('secondary_paired_vs_retained_16_frozen',{}).get(a)
        context=f"{sensitivity['net']:+d}" if sensitivity else 'Unavailable'
        return f"| {LABEL[a]} | {comp['successes'][a]}/20 ({comp['successes'][a]*5}%) | {change} | {context} |"
    table='\n'.join(map(table_row,arms));costs=[json.loads(p.read_text()) for p in sorted(ev.glob('compute_*.json'))
        if not p.name.startswith('compute_total_')];total_cost=sum(r['estimated_usd'] for r in costs)
    atomic_json(ev/f'compute_total_{args.phase}.json',{'kind':'requested_function_resource_proxy_not_invoice','estimated_usd':total_cost,'calls':costs})
    inference='\n\n'.join(f'**Start {i+1} · {rows[i]["episode"]} · frozen versus {LABEL[best_arm]}**\n\n![Recorded simulator inference]({p.relative_to(exp)})' for i,p in zip(selected,gifs))
    fit_inference=''
    if args.phase=='all':
        models=[arms.index(a) for a in ['frozen',*FITS]]
        row=next((r for r in rows if len({r['flags'][m] for m in models})>1),rows[0]);index=row['index']
        path=exp/f'figures/improvements_all_fits_start_{index}.gif';command=['ffmpeg','-v','error','-y'];filters=[]
        total=max(duration(viewer/f'agent/{m}/env_{index}.mp4') for m in models)/8
        for n,m in enumerate(models):
            command+=['-i',str(viewer/f'agent/{m}/env_{index}.mp4')]
            text=SHORT[arms[m]]+' | '+('success' if flags[m][index] else 'failure')
            filters.append(f"[{n}:v]setpts=PTS/8,tpad=stop_mode=clone:stop_duration=120,trim=duration={total},fps=3,scale=160:160,pad=160:184:0:24:color=white,drawtext=text='{text}':expansion=none:x=4:y=5:fontsize=11:fontcolor=black[v{n}]")
        filters.append('[v0][v1][v2][v3]hstack=inputs=4:shortest=1,split[a][b];[a]palettegen=max_colors=64[p];[b][p]paletteuse=dither=bayer')
        subprocess.run(command+['-filter_complex',';'.join(filters),str(path)],check=True);figures.append(path)
        fit_inference=f'''**All three new fits · start {index+1} · {row['episode']}**

Left to right: frozen, recipe control, action-preserving, task-supervised. This is the first shared start whose outcomes differ across these four policies (or the first start if none differ), an outcome-selected diagnostic example.

![Actual inference from all three new fits]({path.relative_to(exp)})'''
    training_text='''The action-preserving and task-specific training arms are pending. Their results are not included in this blend-only milestone.'''
    if args.phase=='all':
        fit_rows=[]
        for arm in FITS:
            v=fits[arm]['history'][-1]['validation'];fit_rows.append(f"| {LABEL[arm]} | {v['decoded_action_drift']['normalized_rms']:.5f} | {v['task_metrics']['translation_mae_cm']:.2f} | {v['box_iou']:.3f} |")
        reference_drift=fits['recipe']['history'][-1]['validation']['decoded_action_drift']['normalized_rms']
        anchored_drift=fits['anchored']['history'][-1]['validation']['decoded_action_drift']['normalized_rms']
        drift_reduction=100*(1-anchored_drift/reference_drift)
        training_text=f'''All three new fits started from the completed **13-hour P checkpoint**, with the same learned tool-box head, seed-7 batches/crops/noise, preserved action normalization and fixed five-epoch endpoint. They did not start from scratch or continue the old supervised endpoint. Each completed **1,024 policy updates and 1,280 head updates**. All frozen buffers and forbidden parameters stayed exact; strict native reload passed for each checkpoint.

Recipe is the matched supervised control. Anchored adds a weight-1 frozen-P flow-velocity penalty on 16 training histories per update. Task adds a coefficient-0.1 geometry/contact/assembly/hanging head; the other arms learn the same head on detached features. The auxiliary encoder-gradient contribution stays within 10% of the native base gradient before the independent anchor term and gradient clipping. This bounds raw auxiliary gradients, not Adam displacement.

| Fixed final fit | Full decoded action drift (normalized RMS) ↓ | Relative translation MAE (cm) ↓ | Tool-box IoU ↑ |
|---|---:|---:|---:|
{chr(10).join(fit_rows)}

![Measured validation learning](figures/improvements_all_learning.png)

Action anchoring reduced measured full-decoder drift by **{drift_reduction:.1f}%** versus the matched recipe. Translation errors for the anchored and task-supervised fits both round to **1.26 cm**; extra task gradients did not yield a clear improvement in that diagnostic.

Action drift compares complete native action-decoder outputs on sixteen fixed validation histories with identical noise. It is distinct from the training flow-velocity surrogate. Prediction losses and smaller drift are mechanism checks, not task-success substitutes.

![Task-label support](figures/improvements_all_label_coverage.png)

Task targets use **2,385 training and 299 validation rows** from the existing center-crop cache. Geometry is relative to the stand/frame; translations use 0.1 m scaling, rotations use axis vectors and two rotation columns. The four active binary targets are bilateral-finger contacts, assembly, and hanging. Hanging has only **10 positive training rows**, so its learning evidence is limited.

The first label gate stopped before any fit because three-frame persistent success had only **one** positive training row. A documented CPU-only repair reused the exact saved label bytes and excluded only this unsupported channel from loss/learning metrics in all arms. Raw persistence labels/counts remain diagnostic; its unused head output is not interpreted. No support threshold was lowered and no new simulator rollout or target value was added. Every future state stayed within its demonstration. Class weights use train counts only. No test labels were generated; oracle targets are never policy inputs. Existing simulator alignment is reused with the documented dataset robosuite-1.4.1 versus reconstruction-1.5.1 mismatch.'''
    title='IMPROVEMENT_STUDY_REPORT.md' if args.phase=='all' else 'BLEND_RESULTS.md'
    report=f'''# Three improvement experiments · {'completed comparison' if args.phase=='all' else 'blend milestone'}

**{finding}** These are exploratory measurements on repeatedly used familiar validation starts.

| Policy | Native complete-task success | Paired change versus fresh frozen | Net vs retained 16/20 context |
|---|---:|---|---:|
{table}

The last column is a post-hoc sensitivity check against the retained frozen replay, not an additional run or a replacement primary reference.

![Measured outcomes on every shared start](figures/improvements_{args.phase}_results.png)

The frozen and previous-supervised references were evaluated freshly before the candidates. Blends use 25%, 50%, or 75% of the previous supervised weights and the complementary frozen weights. Only floating parameters were interpolated; buffers had to match exactly. Architecture and action normalization remain unchanged. No blend fraction or training epoch was added after viewing scores.

![Paired changes and reconstructed failure stages](figures/improvements_{args.phase}_paired_stages.png)

{training_text}

## Actual inference

The local [interactive comparison](http://127.0.0.1:{4179 if args.phase=='all' else 4180}/) contains **all {len(arms)*20} recordings**, with policy selectors, twenty-start selection, paired outcome filters, synchronized play/pause, speed and seeking. It requires the local viewer server. Persistent viewer storage is `lewam-rich-supervision-storage:/artifacts/three_improvements/{RUN_ID}/viewer_{args.phase}/`.

The previews below are **outcome-selected diagnostic examples** against the highest-scoring candidate; ties use the fixed candidate order. They are not representative estimates. Playback is 8×, sampled at 3 fps. Every clip is trimmed to its actual executed-action count; shorter attempts hold their final frame.

{inference}

{fit_inference}

## What we can conclude

The table measures native full-task completion on the same twenty starts, with policy seed 70007, matching per-start budgets, initial images/states, source code, action units and backend settings. The independent audit checks numeric traces, termination masks, reconstructed stages and native text scores. Contacts are reconstructed proxies; native task flags determine success.

The native policy shares a flow-noise generator across starts. Different stopping/replanning behavior can change later noise assignment; paired gains/losses describe the observed attempts, without isolating a per-start causal effect.

The original P checkpoint had already seen the full demonstration pool. The fifty-start test remains sealed, but this source model is not an unseen-data baseline. These twenty starts have also been inspected repeatedly; selecting a winner here needs independent confirmation before a performance claim. One fit seed and twenty starts do not establish statistical significance. Historical frozen 13/20 versus 16/20, and previous-supervised 12/20 versus 16/20, remain retained and unexplained. Current endpoint repeats do not establish global determinism.

{('![Observed frozen replay variation](figures/improvements_'+args.phase+'_variation.png)') if variation else ''}

{('The fresh frozen replay matches all twenty original 13/20 native videos byte for byte. Against the retained 16/20 replay, all 400 recorded initial fields match, but the first post-step state differs by 2.22 × 10⁻¹⁶; actions first differ at global index 125. This narrows where the traces separate, without establishing the cause. Existing CPU-model receipts say unknown. A candidate beating the fresh 13/20 reference therefore remains an exploratory result against an unstable evaluation context.') if variation else ''}

## Evidence and compute

- [Frozen scope and bounds](IMPROVEMENT_STUDY_RUN.md).
- [Independent comparison and checkpoint/trace hashes](evidence/modal/{RUN_ID}/improvements/comparison_{args.phase}.json).
- [Checkpoint registry](evidence/modal/{RUN_ID}/improvements/checkpoints.json).
- Source snapshots, raw traces, task labels, checkpoints and original videos persist on the dedicated project Volume; bulky artifacts are excluded from Git.
- Measured function runtime gives a **${total_cost:.3f} resource proxy** for completed calls at this milestone, not an invoice; build/startup/storage/egress are excluded. RLM resources and ledgers were untouched.

Report/viewer artifact readback, rendered checks and shutdown evidence are recorded separately in the final artifact-verification receipt.
'''
    report_path=exp/title;report_path.write_text(report)
    manifest={'created_at':utc_now(),'comparison_sha256':file_sha256(comp_path),'video_count':len(videos),'videos':videos,
        'files':{n:file_sha256(viewer/n) for n in ['index.html','data.js','data.json']}}
    atomic_json(viewer/'manifest.json',manifest)
    build={'status':'passed','phase':args.phase,'report':title,'report_sha256':file_sha256(report_path),
        'comparison_sha256':file_sha256(comp_path),'renderer_sha256':file_sha256(Path(__file__)),
        'figure_sha256':{p.name:file_sha256(p) for p in figures},'viewer_directory':str(viewer),
        'viewer_hashes':{n:file_sha256(viewer/n) for n in ['index.html','data.js','data.json','manifest.json']},
        'video_count':len(videos),'videos':videos,'test_evaluated':False}
    atomic_json(ev/f'report_build_{args.phase}.json',build)
    print(json.dumps({'status':'passed','scores':dict(zip(arms,scores)),'viewer':str(viewer),'report':str(report_path)},indent=2))


if __name__=='__main__':main()
