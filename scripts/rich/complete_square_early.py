"""Reconcile pass30 validation against retained pass120 references; no ML calls."""
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import hashlib,json,shutil,sys
import numpy as np
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
from lewam.rich_supervision.square_early import RUN_ID,SOURCE_RUN_ID
from lewam.rich_supervision.provenance import atomic_json,file_sha256,utc_now
from lewam.rich_supervision.replay import array_sha256
from lewam.rich_supervision.coverage import episode_seed
EXP=ROOT/'experiments/rich_supervision';EV=EXP/'evidence/modal'/RUN_ID;OLD=EXP/'evidence/modal'/SOURCE_RUN_ID
ART=ROOT.parent/'artifacts/square_early';VIEWER=ROOT.parent/'artifacts/square_early_viewer'
PREFIX=f'/results/rich_supervision/modal/{RUN_ID}'

def read(path):return json.loads(path.read_text())
def synchronize(volume):
    for entry in volume.iterdir(PREFIX,recursive=True):
        if Path(entry.path).suffix not in {'.json','.xml','.txt'} or Path(entry.path).name=='noise_trace.json':continue
        target=EV/Path(entry.path.lstrip('/')).relative_to(PREFIX.lstrip('/'));target.parent.mkdir(parents=True,exist_ok=True)
        target.write_bytes(b''.join(volume.read_file(entry.path)))

def analyze(volume):
    from scripts.rich.analyze_coverage import paired
    from scripts.rich.report_improvements import frame_count
    assert read(EV/'controller_summary.json')['status']=='passed'
    audit=read(EV/'checkpoint_verification.json');assert audit['status']=='passed'
    assert audit['contract_sha256']==file_sha256(EXP/'SQUARE_EARLY_RUN.md')
    source=read(EV/'launch_source/source_manifest.json')
    for name,digest in source['files'].items():assert file_sha256(EV/'launch_source/source'/name)==digest
    previous=read(OLD/'comparison.json');assert previous['status']=='passed'
    outcomes={};comparisons={};verified=[]
    def retrieve(remote,path,digest):
        if not path.exists():path.parent.mkdir(parents=True,exist_ok=True);path.write_bytes(b''.join(volume.read_file(remote)))
        assert file_sha256(path)==digest
        return path
    for seed in (70007,170007):
        for arm in ('vanilla','location'):
            key=f'{arm}_validation_{seed}';out=read(EV/'evaluations'/key/'outcome.json');ref=previous['outcomes'][key]
            assert out['status']=='passed' and out['episodes']==len(out['records'])==30 and out['pass_number']==30 and not out['test_evaluated']
            assert out['checkpoint_sha256']==audit['arms'][arm]['checkpoint_sha256'] and out['split_sha256']==ref['split_sha256']
            assert out['successes']==sum(out['episode_successes'])==sum(r['success'] for r in out['records'])
            assert [r['episode_id'] for r in out['records']]==[r['episode_id'] for r in ref['records']]
            assert [r['initial'] for r in out['records']]==[r['initial'] for r in ref['records']]
            noise_path=retrieve(f'{PREFIX}/evaluations/{key}/noise_trace.json',ART/'numeric'/key/'noise_trace.json',out['noise_sha256'])
            new_noise=json.loads(noise_path.read_text());old_noise_path=ROOT.parent/'artifacts/square/numeric'/key/'noise_trace.json'
            assert file_sha256(old_noise_path)==ref['noise_sha256']
            old_noise={(r['episode_id'],r['replan']):r['noise_sha256'] for r in read(old_noise_path)}
            common=0
            for row in new_noise:
                assert row['seed']==episode_seed(row['episode_id'],seed,row['replan'])
                k=row['episode_id'],row['replan']
                if k in old_noise:assert row['noise_sha256']==old_noise[k];common+=1
            assert common>=30
            for record in out['records']:
                ep=record['episode_id'];numeric=retrieve(f'{PREFIX}/evaluations/{key}/{ep}.npz',ART/'numeric'/key/(ep+'.npz'),record['trace_sha256'])
                with np.load(numeric) as trace:
                    assert len(trace['actions'])==record['steps']<=400 and np.isfinite(trace['actions']).all() and np.max(np.abs(trace['actions']))<=1.000001
                    assert bool(trace['success'].any())==record['success'] and array_sha256(trace['states'][0])==record['initial']['state']
                    assert trace['input_rgb_sha256'][0].decode()==record['initial']['rgb']
                video=retrieve(f'{PREFIX}/evaluations/{key}/{ep}.mp4',ART/'videos'/key/(ep+'.mp4'),record['video_sha256'])
                assert frame_count(video)==record['video_frames']==record['steps']+1
                verified.append(dict(key=key,episode_id=ep,trace_sha256=record['trace_sha256'],video_sha256=record['video_sha256']))
            outcomes[key]=out;comparisons[key]=dict(early=out['successes'],final=ref['successes'],paired=paired(ref['episode_successes'],out['episode_successes']))
    cost=sum(read(p)['resource_proxy_usd_not_invoice'] for p in EV.glob('compute_*.json'))
    atomic_json(EV/'comparison.json',dict(status='passed',checked_at=utc_now(),outcomes=outcomes,comparisons=comparisons,
        verified_new_recordings=verified,new_rollouts=120,reused_reference_rollouts=120,unique_validation_starts=30,fit_seed=42,
        original_comparison_sha256=file_sha256(OLD/'comparison.json'),resource_proxy_usd_not_invoice=cost,new_training_updates=0,test_evaluated=False))

def report():
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from scripts.rich.report_coverage import inference_gif
    d=read(EV/'comparison.json');old=read(OLD/'comparison.json');methods=[];rows=[];manifest={}
    for seed in (70007,170007):
        for arm in ('vanilla','location'):
            key=f'{arm}_validation_{seed}'
            for number,container in ((30,d['outcomes']),(120,old['outcomes'])):
                methods.append(dict(key=f'{key}_p{number}',arm=arm,flow_seed=seed,pass_number=number,
                    name=f'{arm.title()} · pass{number} · noise{seed}',successes=container[key]['successes']))
    ids=[r['episode_id'] for r in d['outcomes']['vanilla_validation_70007']['records']]
    VIEWER.mkdir(parents=True,exist_ok=True)
    for i,ep in enumerate(ids):
        attempts=[]
        for method in methods:
            key=f"{method['arm']}_validation_{method['flow_seed']}";early=method['pass_number']==30
            record=(d['outcomes'] if early else old['outcomes'])[key]['records'][i]
            source=(ART if early else ROOT.parent/'artifacts/square')/'videos'/key/(ep+'.mp4')
            assert file_sha256(source)==record['video_sha256']
            relative=f"agent/{method['key']}/{ep}.mp4";target=VIEWER/relative;target.parent.mkdir(parents=True,exist_ok=True)
            if not target.exists():shutil.copyfile(source,target)
            assert file_sha256(target)==record['video_sha256'];manifest[relative]=dict(sha256=record['video_sha256'],reused_reference=not early)
            attempts.append(dict(video=relative,success=record['success'],source_sha256=record['video_sha256']))
        rows.append(dict(episode=ep,attempts=attempts))
    ordered_keys=[f'{arm}_validation_{seed}' for seed in (70007,170007) for arm in ('vanilla','location')]
    finding='Pass30 minus pass120: '+', '.join(f"{key.replace('_validation_',' noise ')} {d['comparisons'][key]['paired']['net']:+d}" for key in ordered_keys)+'. Validation only; pass120 recordings are reused.'
    data=dict(methods=methods,rows=rows,partition='validation',finding=finding,scope='Square validation:30 shared starts, one training seed;120 new pass30 recordings plus120 reused pass120 references. TEST remains closed to further selection.')
    atomic_json(VIEWER/'data.json',data);(VIEWER/'data.js').write_text('window.RECOVERY_DATA = '+json.dumps(data)+';\n')
    template=(ROOT/'scripts/rich/square_viewer.html').read_text().replace('Square: vanilla versus relative-location supervision','Square: stop at30 or continue to120?')
    template=template.replace("m.arm==='location'&&m.flow_seed===DATA.methods[0].flow_seed","m.arm===DATA.methods[0].arm&&m.pass_number===120&&m.flow_seed===DATA.methods[0].flow_seed")
    (VIEWER/'index.html').write_text(template);atomic_json(VIEWER/'manifest.json',dict(status='passed',videos=manifest))
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':11,'axes.spines.top':False,'axes.spines.right':False})
    fig,ax=plt.subplots(figsize=(11,5.5));fig.subplots_adjust(top=.8,bottom=.22)
    keys=ordered_keys;x=np.arange(4)
    for shift,field,color,label in [(-.18,'early','#42657e','Pass30 · new'),(.18,'final','#c47a20','Pass120 · reused')]:
        bars=ax.bar(x+shift,[d['comparisons'][k][field] for k in keys],.36,color=color,label=label);ax.bar_label(bars,padding=4)
    ax.set(xticks=x,xticklabels=[k.replace('_validation_','\nnoise ') for k in keys],ylabel='Completed tasks /30',ylim=(0,34))
    ax.legend(frameon=False);ax.grid(axis='y',alpha=.15);ax.set_axisbelow(True);fig.suptitle('Does stopping earlier improve native task completion?',fontsize=16)
    fig.text(.06,.04,'Measured validation only. The same30 starts are reused at both noise seeds. One original training pair;\npass30 was chosen from offline validation history before these new rollouts. No TEST rerun or new fit.',fontsize=10)
    figure=EXP/'figures/square_early_success.png';fig.savefig(figure,dpi=160);plt.close(fig)
    gif=EXP/'figures/square_early_first_validation.gif'
    inference_gif(VIEWER/rows[0]['attempts'][0]['video'],VIEWER/rows[0]['attempts'][1]['video'],gif,'Vanilla pass30 - new','Vanilla pass120 - reused')
    table='\n'.join(f"| {key} | {v['early']}/30 | {v['final']}/30 | {v['paired']['gained']} | {v['paired']['lost']} | {v['paired']['net']:+d} |" for key,v in d['comparisons'].items())
    conclusion=('Stopping at pass30 reduced task completion in all four matched comparisons. The lower offline validation action loss did not identify the better controller. This refines the original diagnosis: late offline-loss overfitting is visible, but it does not establish that task-completion performance deteriorated. Pass120 controls the task better than pass30 here; retain it as the reference. Future checkpoint selection should include declared validation task rollouts, with an independent final evaluation reserved for confirmation.'
                if all(d['comparisons'][key]['paired']['net']<0 for key in keys) else
                'The paired comparisons above determine whether stopping earlier helps each arm/noise setting. Lower offline validation loss alone is insufficient to choose a controller; no TEST claim or automatic checkpoint promotion follows.')
    losses='\n'.join(f"| {arm} | {read(OLD/'fits'/arm/'history.json')[29]['validation']['act']:.3f} | {read(OLD/'fits'/arm/'history.json')[119]['validation']['act']:.3f} |" for arm in ('vanilla','location'))
    report_path=EXP/'SQUARE_EARLY_REPORT.md'
    report_path.write_text('# Square: stopping before late offline overfitting\n\nAll120 declared new pass30 validation recordings completed;120 pass120 reference recordings are reused. No training or TEST rerun occurred.\n\n'
        '**Finding:** '+conclusion+'\n\n![Task completion](figures/square_early_success.png)\n\n| Arm/noise | Pass30, new | Pass120, reused | Gained | Lost | Net |\n|---|---:|---:|---:|---:|---:|\n'+table+'\n\n'
        '| Offline validation action loss, lower is better | Pass30 | Pass120 |\n|---|---:|---:|\n'+losses+'\n\n'
        'The audit strictly reloaded both retained pass30 models and reproduced all4,390 native validation decision points to1e-5 tolerance. Both weights already received30 complete TRAIN passes /8,070 updates; no optimizer ran in this continuation. Pass30 is the earliest retained snapshot; exact pass21/28 minimum checkpoints are unavailable. Those lower offline losses alone do not prove better closed-loop control; the table reports the actual task result.\n\n'
        '[Watch all matched validation inference](http://127.0.0.1:4189/)\n\n![First fixed validation case](figures/square_early_first_validation.gif)\n\n'
        'This is retrospective validation tuning on the same30 starts at two noise seeds, not60 independent demonstrations or two training replicas. Both endpoints belong to the same original training trajectories. The already-opened Square TEST is not rerun or used to select a winner; original pass120 TEST results remain unchanged. Earlier stopping cannot be assumed to improve every arm or seed. Independent confirmation remains pending.\n\n'
        f"Exact initial states/RGB/controllers/hidden arrays and common noise hashes match the references. All numeric traces and120 new videos passed hash/frame/outcome checks. Requested-function resource proxy${d['resource_proxy_usd_not_invoice']:.3f}, not invoice; startup/build/storage/egress excluded. Source and checkpoint hashes are retained in `evidence/modal/{RUN_ID}/`. Bulky files stay on the dedicated LeWAM Volume under `/results/rich_supervision/modal/{RUN_ID}/` and `/artifacts/square/{RUN_ID}/`. RLM resources and Tool Hang TEST are untouched.\n\n"
        '[Fixed protocol](SQUARE_EARLY_RUN.md) · [Original diagnosis](SQUARE_DIAGNOSIS.md).\n')
    atomic_json(EV/'report_build.json',dict(status='passed',report_sha256=file_sha256(report_path),figures={p.name:file_sha256(p) for p in (figure,gif)},viewer=str(VIEWER)))
