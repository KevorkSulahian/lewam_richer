"""CPU-only evidence verification, figures and a persistent inference viewer."""
from pathlib import Path
import argparse,json,sys,subprocess,shutil,hashlib
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
import numpy as np
from lewam.rich_supervision.square_corrections import *
from lewam.rich_supervision.provenance import atomic_json,file_sha256,utc_now

def read(p):return json.loads(Path(p).read_text())
def main():
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from concurrent.futures import ThreadPoolExecutor
    p=argparse.ArgumentParser();p.add_argument('--storage',type=Path,required=True);p.add_argument('--qualification',required=True);a=p.parse_args()
    root=output_root(a.storage);out=root/'publication';fig=out/'figures';fig.mkdir(parents=True,exist_ok=True)
    qroot=root/'qualification'/a.qualification;qualification=read(qroot/'records.json');gate=read(qroot/'gate.json') if (qroot/'gate.json').exists() else dict(passed=False)
    plt.rcParams.update({'figure.facecolor':'#f8fafc','axes.facecolor':'#fff','axes.spines.top':False,'axes.spines.right':False,'font.size':10})
    demos=sorted({r['episode_id'] for r in qualification});table=np.full((2,len(demos)),np.nan)
    for r in qualification:table[0 if r['kind']=='control' else 1,demos.index(r['episode_id'])]=r['qualified_success']
    f,ax=plt.subplots(figsize=(12,2.5));ax.imshow(table,vmin=0,vmax=1,cmap='RdYlGn',aspect='auto');ax.set_yticks([0,1],['Clean','Physical miss'])
    ax.set_xticks(range(len(demos)),demos,rotation=45,ha='right');ax.set_title('Independent TRAIN controller qualification · green = verified completion')
    f.tight_layout();f.savefig(fig/'qualification.png',dpi=160);plt.close(f)
    text=['# Square corrective-data experiment','',f'Updated {utc_now()}. Measured results below; pending stages are labelled explicitly.','',
        f'Qualification: **{"passed" if gate.get("passed") else "not passed"}**. '+json.dumps(gate),'','![TRAIN correction qualification](figures/qualification.png)','']
    if (root/'failure_context.json').exists():text.extend(['Recorded stop: `'+json.dumps(read(root/'failure_context.json'))+'`.',''])
    inventory={};methods=[];evaluation_complete=all((root/'evaluations'/f'{arm}_p{n}_s{s}'/'outcome.json').exists() for arm in ('control','corrective') for n in (10,20) for s in SEEDS)
    if evaluation_complete:
        original=a.storage/'results/rich_supervision/modal'/SOURCE_RUN
        for seed in SEEDS:
            key=f'vanilla_validation_{seed}';r=read(original/'evaluations'/key/'outcome.json')
            assert r['successes']==24 and r['checkpoint_sha256']==SOURCE_SHA
            methods.append(dict(key=f'frozen_s{seed}',label=f'Frozen · noise {seed}',seed=seed,arm='frozen',pass_number=0,reused=True,outcome=r,path=original/'evaluations'/key))
        for arm in ('control','corrective'):
            for n in (10,20):
                for seed in SEEDS:
                    key=f'{arm}_p{n}_s{seed}';r=read(root/'evaluations'/key/'outcome.json')
                    methods.append(dict(key=key,label=f'{arm.title()} +{n} · noise {seed}',seed=seed,arm=arm,pass_number=n,reused=False,outcome=r,path=root/'evaluations'/key))
        totals={(arm,n):sum(m['outcome']['successes'] for m in methods if m['arm']==arm and m['pass_number']==n) for arm,n in [('frozen',0),('control',10),('control',20),('corrective',10),('corrective',20)]}
        ranking=sorted(totals,key=lambda key:(-totals[key],key[0]!='frozen',key[1]))
        verdict=('Retain the frozen model.' if ranking[0]==('frozen',0) else 'The exploratory leading checkpoint needs independent confirmation; no automatic promotion.')
        text[2:2]=[f"**Measured result:** frozen {totals[('frozen',0)]}/60 ({totals[('frozen',0)]/60:.1%}); ordinary +20 {totals[('control',20)]}/60 ({totals[('control',20)]/60:.1%}); corrective +20 {totals[('corrective',20)]}/60 ({totals[('corrective',20)]/60:.1%}). {verdict}",'','The primary comparison uses the fixed pass-20 endpoints on the same 30 validation starts and two action-noise settings. One fine-tuning seed and repeated validation make this an exploratory result.','']
        ids=[r['episode_id'] for r in methods[0]['outcome']['records']];assert len(ids)==30
        jobs=[]
        for m in methods:
            assert [r['episode_id'] for r in m['outcome']['records']]==ids and m['outcome']['episodes']==30
            for r in m['outcome']['records']:jobs.append((m,r))
        def verify(job):
            m,r=job;ep=r['episode_id'];path=m['path'];trace=path/f'{ep}.npz';video=path/f'{ep}.mp4'
            assert file_sha256(trace)==r['trace_sha256'] and file_sha256(video)==r['video_sha256']
            with np.load(trace) as t:
                verify_rollout_trace(t,r)
            frames=int(subprocess.check_output(['ffprobe','-v','error','-select_streams','v:0','-count_frames','-show_entries','stream=nb_read_frames','-of','csv=p=0',str(video)],text=True))
            assert frames==r['steps']+1
            target=out/'media'/m['key']/video.name;target.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(video,target)
            assert file_sha256(target)==r['video_sha256']
            return dict(method=m['key'],episode_id=ep,trace_sha256=r['trace_sha256'],video_sha256=r['video_sha256'],frames=frames,reused=m['reused'])
        with ThreadPoolExecutor(4) as pool:verified=list(pool.map(verify,jobs))
        matrix=np.array([[r['success'] for r in m['outcome']['records']] for m in methods],int)
        f,axes=plt.subplots(1,2,figsize=(14,5),gridspec_kw={'width_ratios':[1,2.1]})
        labels=[m['label'] for m in methods];counts=matrix.sum(1);colors=['#64748b' if m['arm']=='frozen' else '#2563eb' if m['arm']=='control' else '#0d9488' for m in methods]
        axes[0].barh(range(10),counts,color=colors);axes[0].set_yticks(range(10),labels);axes[0].invert_yaxis();axes[0].set_xlim(0,30);axes[0].set_xlabel('Native completions / 30')
        for i,c in enumerate(counts):axes[0].text(c+.2,i,str(c),va='center')
        axes[1].imshow(matrix,vmin=0,vmax=1,cmap='RdYlGn',aspect='auto');axes[1].set_yticks(range(10),labels);axes[1].set_xticks(range(30),ids,rotation=90);axes[1].set_title('Same 30 starts · green success / red failure')
        f.suptitle('Square validation · execute 5 actions · fixed 400-action budget');f.tight_layout();f.savefig(fig/'completion.png',dpi=170);plt.close(f)
        f,axes=plt.subplots(1,2,figsize=(11,4))
        for arm,color in [('control','#2563eb'),('corrective','#0d9488')]:
            history=read(root/'fits'/arm/'history.json')
            for ax,part in zip(axes,['training','validation']):ax.plot([r['pass_number'] for r in history],[r[part]['act'] for r in history],label=arm,color=color)
        for ax,title in zip(axes,['Training mixture action loss','Ordinary validation action loss']):ax.set_title(title);ax.set_xlabel('Complete additional anchor passes');ax.legend()
        f.tight_layout();f.savefig(fig/'learning.png',dpi=170);plt.close(f)
        comparisons={}
        text.extend(['| Model | Noise 70007 | Noise 170007 | Mean |','|---|---:|---:|---:|','| Frozen (reused) | 24/30 | 24/30 | 80.0% |'])
        for arm in ('control','corrective'):
            for n in (10,20):
                picked=[m for m in methods if m['arm']==arm and m['pass_number']==n];values=[m['outcome']['successes'] for m in picked]
                text.append(f'| {arm.title()} +{n} passes | {values[0]}/30 | {values[1]}/30 | {sum(values)/60:.1%} |')
        for seed in SEEDS:
            control=next(m for m in methods if m['arm']=='control' and m['pass_number']==20 and m['seed']==seed)
            corrective=next(m for m in methods if m['arm']=='corrective' and m['pass_number']==20 and m['seed']==seed)
            old=np.array(control['outcome']['episode_successes'],bool);new=np.array(corrective['outcome']['episode_successes'],bool)
            comparisons[str(seed)]=dict(gained=[ep for ep,x,y in zip(ids,old,new) if y and not x],lost=[ep for ep,x,y in zip(ids,old,new) if x and not y],net=int(new.sum()-old.sum()))
        text.extend(['','![Native completion and paired outcomes](figures/completion.png)','','![Learning curves](figures/learning.png)','',
            'Primary comparison: corrective +20 versus control +20. Gained/lost starts: `'+json.dumps(comparisons)+'`.','',
            'All checkpoints remain exploratory: one fitting seed, two action-noise seeds, and repeatedly inspected validation starts. No new TEST inference or automatic promotion. Training mixture losses have different supplementary targets; compare their trends with care.',''])
        viewer=dict(methods=[{k:v for k,v in m.items() if k not in ('path','outcome')} for m in methods],episodes=ids,
            outcomes={m['key']:{r['episode_id']:r['success'] for r in m['outcome']['records']} for m in methods})
        atomic_json(out/'viewer.json',viewer)
        html='''<!doctype html><html><meta charset="utf-8"><meta name="viewport" content="width=device-width"><title>Square correction comparison</title><style>body{font:16px system-ui;background:#0f172a;color:#e2e8f0;margin:30px}select,button{font:inherit;padding:10px;margin:8px}main{display:flex;flex-wrap:wrap;gap:20px}video{width:min(42vw,560px)}p{max-width:900px}</style><h1>Square: ordinary versus corrective fine-tuning</h1><p>Measured native completion. Same validation starts, original image-only policy, five-action execution. Frozen recordings are reused. One fitting seed; validation has been inspected repeatedly.</p><label>Episode <select id="episode"></select></label><button id="play">Play both</button><main><section><select id="left"></select><p id="ls"></p><video id="lv" controls loop muted playsinline></video></section><section><select id="right"></select><p id="rs"></p><video id="rv" controls loop muted playsinline></video></section></main><script>fetch('viewer.json').then(r=>r.json()).then(d=>{const $=x=>document.getElementById(x);for(const ep of d.episodes)$('episode').add(new Option(ep,ep));for(const side of ['left','right'])for(const m of d.methods)$(side).add(new Option(m.label,m.key));$('left').value='control_p20_s70007';$('right').value='corrective_p20_s70007';function update(){for(const [s,v,t] of [['left','lv','ls'],['right','rv','rs']]){const k=$(s).value,e=$('episode').value;$(v).src='media/'+k+'/'+e+'.mp4';$(t).textContent=d.outcomes[k][e]?'Native success':'Native failure';}}for(const k of ['left','right','episode'])$(k).onchange=update;$('play').onclick=()=>{for(const k of ['lv','rv']){$(k).currentTime=0;$(k).play();}};update();});</script></html>'''
        (out/'index.html').write_text(html)
        atomic_json(out/'comparison.json',dict(status='passed',methods=[dict(key=m['key'],successes=m['outcome']['successes'],reused=m['reused']) for m in methods],
            primary_pairwise=comparisons,verified_recordings=verified,new_rollouts=240,reused_reference_rollouts=60,test_access=False))
    else:
        text.extend(['**Training/evaluation results are pending or stopped at the recorded quality gate. No improvement is claimed.**',''])
    if (root/'collection/summary.json').exists():text.extend(['Collection: `'+json.dumps(read(root/'collection/summary.json'))+'`.',''])
    text.extend(['Start weights: `'+SOURCE_SHA+'`. Original TRAIN-only normalization is preserved. Simulator poses are collection supervision only; learned inference uses images.','',
        'Raw data, videos and checkpoints are outside Git in Modal Volume `lewam-rich-supervision-storage`, under `/results/rich_supervision/modal/'+RUN_ID+'/` and the separate `/checkpoints/square_{control,corrective}_'+RUN_ID+'/` folders.',''])
    (out/'SQUARE_CORRECTIONS_REPORT.md').write_text('\n'.join(text))
    files=[p for p in out.rglob('*') if p.is_file() and p.name not in ('archive_manifest.json','archive_readback.json')]
    atomic_json(out/'archive_manifest.json',dict(status='built_readback_pending',evaluation_complete=evaluation_complete,files={str(p.relative_to(out)):dict(sha256=file_sha256(p),bytes=p.stat().st_size) for p in files},
        browser_qa='pending workspace readback',git_publication='pending workspace readback'))
    print(json.dumps(dict(status='passed',evaluation_complete=evaluation_complete,files=len(files))),flush=True)
if __name__=='__main__':main()
