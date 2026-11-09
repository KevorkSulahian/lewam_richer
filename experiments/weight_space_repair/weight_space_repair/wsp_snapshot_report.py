"""Compare saved candidate predictions with byte-matched inputs, no inference."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from .checkpoints import sha256_file
from .wsp_io import atomic_json
from .wsp_store import patch_identity


def chunk_effect(original, edited, mean, std):
    for name in ('z_history','history_pad','action_noise','rgb_history'):
        a,b=original[name],edited[name]
        if a.dtype!=b.dtype or a.shape!=b.shape or a.tobytes()!=b.tobytes():
            raise ValueError(f'snapshot inputs differ: {name}')
    a=np.asarray(original['action_chunk'],dtype=np.float64).reshape(-1,7)
    b=np.asarray(edited['action_chunk'],dtype=np.float64).reshape(-1,7)
    old=np.clip(a[:2]*std+mean,-1,1);new=np.clip(b[:2]*std+mean,-1,1)
    return dict(max_abs_chunk_delta=float(np.max(np.abs(b-a))),
        clipped_command_rms_first2=float(np.sqrt(np.mean((new-old)**2))),
        clipped_gripper_delta_first2=float((new[:,6]-old[:,6]).mean()),
        gripper_sign_flips_first2=int(np.sum((new[:,6]>0)!=(old[:,6]>0))),
        scope='shared saved pixels/history/noise; analytic command conversion, not a native rollout')


def load_arrays(path):
    with np.load(path,allow_pickle=False) as arrays:
        return {key:arrays[key].copy() for key in arrays.files}


def build(run, output):
    run,output=Path(run),Path(output)
    if not any((run/name).exists() for name in ('completion.json','infrastructure_stop.json','budget_stop.json')):
        raise ValueError('terminal pilot required')
    c=json.loads((run/'intent.json').read_text());setup=Path(c['setup_root'])
    setup_c=json.loads((setup/'SETUP_CONTRACT.json').read_text())
    cfg=json.loads(Path(setup_c['config']).read_text());catalog=json.loads((setup/'practice_catalog_public.json').read_text())
    mean=np.asarray(cfg['action_mean']);std=np.maximum(np.asarray(cfg['action_std']),1e-6)
    output.mkdir(parents=True,exist_ok=False);all_rows=[];figures=[];native_pairs=[]
    for planned in c['sessions']:
        name=planned['session_id'];root=run/name;originals={};edited=[]
        stats={}
        for directory in (root/'kernel/work').glob('submission_*'):
            if (directory/'manifest.json').exists():
                stats[patch_identity(directory)]=json.loads((directory/'manifest.json').read_text())['stats']
        for record in sorted((root/'forward_requests').glob('*.json')):
            dispatch=json.loads(record.read_text())
            if dispatch.get('status')!='complete' or dispatch.get('kind')!='snapshot':continue
            for case,models in dispatch['result'].items():
                for model,row in models.items():
                    path=root/'kernel/work/forward'/row['result_array']
                    if sha256_file(path)!=row['array_sha256']:raise ValueError('snapshot readback mismatch')
                    item=dict(case=case,path=path,request=record.stem,candidate=dispatch.get('candidate_sha256'))
                    if model=='original':originals.setdefault(case,[]).append(item)
                    else:edited.append(item)
        rows=[]
        for item in edited:
            candidate=load_arrays(item['path']);matches=[]
            for baseline in originals.get(item['case'],[]):
                original=load_arrays(baseline['path'])
                try:effect=chunk_effect(original,candidate,mean,std)
                except ValueError:continue
                matches.append((baseline,original,effect))
            if not matches:raise ValueError('edited snapshot has no identical-input baseline')
            first=matches[0]
            if any(not np.array_equal(first[1]['action_chunk'],other[1]['action_chunk']) for other in matches[1:]):
                raise ValueError('baseline predictions disagree on identical inputs')
            row=dict(session=name,case=item['case'],request=item['request'],candidate=item['candidate'],
                stats=stats.get(item['candidate']),baseline_sha256=sha256_file(first[0]['path']),
                edited_sha256=sha256_file(item['path']),**first[2])
            rows.append(row);all_rows.append(row)
        baseline_rollouts={};candidate_rollouts=[]
        for record in sorted((root/'forward_requests').glob('*.json')):
            dispatch=json.loads(record.read_text())
            if dispatch.get('status')!='complete' or dispatch.get('kind')!='rollout':continue
            for case,models in dispatch['result'].items():
                for model,row in models.items():
                    item=dict(case=case,row=row,candidate=dispatch.get('candidate_sha256'))
                    if model=='original':baseline_rollouts[case]=item
                    elif stats.get(item['candidate'],{}).get('changed_parameters',0)>0:candidate_rollouts.append(item)
        for item in candidate_rollouts:
            reference=baseline_rollouts[item['case']];left,right=reference['row'],item['row']
            source=root/'kernel/work/forward'/left['trace_result_array'];candidate=root/'kernel/work/forward'/right['trace_result_array']
            if sha256_file(source)!=left['trace_sha256'] or sha256_file(candidate)!=right['trace_sha256']:
                raise ValueError('native trace readback mismatch')
            with np.load(source) as a,np.load(candidate) as b:
                common=min(len(a['noise']),len(b['noise']))
                if (not np.array_equal(a['rgb'][0],b['rgb'][0]) or not np.array_equal(a['states'][0],b['states'][0])
                        or not np.array_equal(a['noise'][:common],b['noise'][:common])):
                    raise ValueError('native trials do not share the locked start/noise')
                pair=dict(session=name,case=item['case'],candidate=item['candidate'],stats=stats[item['candidate']],
                    original_success=left['native_success'],edited_success=right['native_success'],
                    original_max_raise_cm=left['max_raise_cm'],edited_max_raise_cm=right['max_raise_cm'],
                    original_category=left['descriptive_failure_category'],edited_category=right['descriptive_failure_category'])
                native_pairs.append(pair)
                if left['native_success']:continue
                fig,axes=plt.subplots(1,2,figsize=(11,3.8),gridspec_kw=dict(width_ratios=[2,1]))
                for trace,label,color in ((a,'Frozen source','#406d8c'),(b,'Tested edit','#bd7836')):
                    actions=trace['actions'];n=min(140,len(actions))
                    axes[0].step(range(n),actions[:n,6],where='post',label=label,color=color,alpha=.85)
                axes[0].set(xlabel='Executed action index (first 140 shown)',ylabel='Executed gripper command',ylim=(-1.1,1.1))
                axes[0].legend(frameon=False,fontsize=8)
                bars=axes[1].bar(['Frozen','Tested edit'],[left['max_raise_cm'],right['max_raise_cm']],color=['#406d8c','#bd7836'])
                axes[1].bar_label(bars,fmt='%.2f',padding=3);axes[1].axhline(0,color='#999999',linewidth=.6)
                axes[1].set(ylabel='Maximum nut Δz from initial (cm)');axes[1].margins(y=.2)
                identity='Original LeWAM' if planned['profile']=='X' else 'New FIT-rich LeWAM'
                fig.suptitle(identity+f" / {item['case']}\nNative completion: frozen {left['native_success']} / edit {right['native_success']}",fontsize=12)
                fig.text(.02,.01,'Same initial state and noise. Trajectories diverge after changed actions; this is not an isolated time-local intervention.',fontsize=8)
                fig.tight_layout(rect=(0,.05,1,.92));filename=f"{name}_{item['case']}_native.png";fig.savefig(output/filename,dpi=170);plt.close(fig);figures.append(filename)
        if not rows:continue
        cases=sorted({r['case'] for r in rows});requests=sorted({r['request'] for r in rows})
        fig,axes=plt.subplots(2,1,figsize=(max(10,len(cases)*1.25),max(6.5,len(requests)*1.2+3)),squeeze=False)
        for ax,key,title,diverging in zip(axes[:,0],
                ('clipped_gripper_delta_first2','clipped_command_rms_first2'),
                ('Change in clipped gripper command','RMS change in clipped 7D command'),(True,False)):
            values=np.full((len(requests),len(cases)),np.nan)
            for row in rows:values[requests.index(row['request']),cases.index(row['case'])]=row[key]
            maximum=max(float(np.nanmax(np.abs(values))),1e-6)
            im=ax.imshow(values,cmap='RdBu_r' if diverging else 'Blues',vmin=-maximum if diverging else 0,vmax=maximum,aspect='auto')
            for y,x in zip(*np.where(np.isfinite(values))):
                ax.text(x,y,f'{values[y,x]:.3g}',ha='center',va='center',fontsize=8,
                    color='white' if abs(values[y,x])>.6*maximum else '#222222')
            labels=[]
            for request in requests:
                stat=next(r['stats'] for r in rows if r['request']==request)
                labels.append(request+(f"\n{stat['changed_parameters']} coords; L2 {stat['l2_delta']:.3g}" if stat else ''))
            ticks=[]
            for case in cases:
                meta=catalog[case]
                ticks.append(f"s{case.removeprefix('snapshot_')}\nT{meta.get('trajectory_slot','?')}/E{meta.get('episode_id','?').removeprefix('episode_')}\nt={meta.get('replan_step','?')}")
            ax.set(title=title,xticks=range(len(cases)),xticklabels=ticks,yticks=range(len(requests)),yticklabels=labels)
            ax.tick_params(labelsize=8);fig.colorbar(im,ax=ax,shrink=.7)
        fig.suptitle(('Original LeWAM' if planned['profile']=='X' else 'New FIT-rich LeWAM')+' — saved candidate probes')
        fig.text(.01,.01,'First two proposed actions; same saved inputs. Negative gripper change means less closing. These are not task-success measurements.',fontsize=9)
        fig.tight_layout(rect=(0,.06,1,.94));filename=f'{name}.png';fig.savefig(output/filename,dpi=170);plt.close(fig);figures.append(filename)
    result=dict(rows=all_rows,native_candidate_pairs=native_pairs,figures=figures,source_sha256=sha256_file(__file__),native_predictions=0,llm_calls=0,
        interpretation='all saved edited snapshots with matching baseline inputs; no candidate selected using this report')
    atomic_json(output/'summary.json',result);return result


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--run',type=Path,required=True);parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args();build(args.run,args.output)
