"""Read-only reconciliation/report of frozen Square checkpoint/cadence candidates."""
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import hashlib,json,shutil,sys
import numpy as np
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
from lewam.rich_supervision.square_score import *
from lewam.rich_supervision.provenance import atomic_json,file_sha256,utc_now
from lewam.rich_supervision.replay import array_sha256
from lewam.rich_supervision.coverage import episode_seed
EXP=ROOT/'experiments/rich_supervision';EV=EXP/'evidence/modal'/RUN_ID;OLD=EXP/'evidence/modal'/SOURCE_RUN_ID
ART=ROOT.parent/'artifacts/square_score';VIEWER=ROOT.parent/'artifacts/square_score_viewer';PREFIX=f'/results/rich_supervision/modal/{RUN_ID}'
def read(path):return json.loads(path.read_text())

def synchronize(volume):
    for entry in volume.iterdir(PREFIX,recursive=True):
        if Path(entry.path).suffix not in {'.json','.xml','.txt'} or Path(entry.path).name=='noise_trace.json':continue
        path=EV/Path(entry.path.lstrip('/')).relative_to(PREFIX.lstrip('/'));path.parent.mkdir(parents=True,exist_ok=True)
        path.write_bytes(b''.join(volume.read_file(entry.path)))

def analyze(volume):
    from scripts.rich.analyze_coverage import paired
    from scripts.rich.report_improvements import frame_count
    summary=read(EV/'controller_summary.json');assert summary['status']=='passed'
    assert [r['label'] for r in summary['calls']]==['audit',*[r['case_id'] for r in cases()]]
    assert all(r['status']=='passed' for r in summary['calls']) and len({r['call_id'] for r in summary['calls']})==17
    checked=read(EV/'checkpoint_verification.json');assert checked['status']=='passed'
    assert checked['contract_sha256']==file_sha256(EXP/'SQUARE_SCORE_RUN.md')
    manifest=read(EV/'launch_source/source_manifest.json')
    for name,digest in manifest['files'].items():assert file_sha256(EV/'launch_source/source'/name)==digest
    previous=read(OLD/'comparison.json');assert previous['status']=='passed'
    outcomes={};comparisons={};files=[]
    def get(remote,path,digest):
        if not path.exists():path.parent.mkdir(parents=True,exist_ok=True);path.write_bytes(b''.join(volume.read_file(remote)))
        assert file_sha256(path)==digest
        return path
    for case in cases():
        key=case['case_id'];out=read(EV/'evaluations'/key/'outcome.json');ref_key=f"{case['arm']}_validation_{case['flow_seed']}";ref=previous['outcomes'][ref_key]
        assert out['status']=='passed' and out['case_id']==key and out['episodes']==len(out['records'])==30 and not out['test_evaluated']
        assert out['execute']==case['execute'] and out['pass_number']==case['pass_number'] and out['flow_seed']==case['flow_seed']
        checkpoint=checked['checkpoints'][checkpoint_key(case)]
        assert out['checkpoint_sha256']==checkpoint['sha256'] and out['config_sha256']==checkpoint['config_sha256']
        assert out['split_sha256']==ref['split_sha256'] and out['successes']==sum(out['episode_successes'])==sum(r['success'] for r in out['records'])
        assert [r['episode_id'] for r in out['records']]==[r['episode_id'] for r in ref['records']]
        assert [r['initial'] for r in out['records']]==[r['initial'] for r in ref['records']]
        noise=get(f'{PREFIX}/evaluations/{key}/noise_trace.json',ART/'numeric'/key/'noise_trace.json',out['noise_sha256'])
        ref_noise=ROOT.parent/'artifacts/square/numeric'/ref_key/'noise_trace.json';assert file_sha256(ref_noise)==ref['noise_sha256']
        old_noise={(r['episode_id'],r['replan']):r['noise_sha256'] for r in read(ref_noise)};shared=0;counts={}
        for row in read(noise):
            assert row['seed']==episode_seed(row['episode_id'],case['flow_seed'],row['replan'])
            assert row['environment_step']==row['replan']*case['execute']
            counts[row['episode_id']]=counts.get(row['episode_id'],0)+1
            pair=row['episode_id'],row['replan']
            if pair in old_noise:assert row['noise_sha256']==old_noise[pair];shared+=1
        assert shared>=30
        for record in out['records']:
            assert counts[record['episode_id']]==int(np.ceil(record['steps']/case['execute']))
            for suffix,field in (('npz','trace_sha256'),('mp4','video_sha256')):
                path=ART/('numeric' if suffix=='npz' else 'videos')/key/(record['episode_id']+'.'+suffix)
                files.append((f"{PREFIX}/evaluations/{key}/{record['episode_id']}.{suffix}",path,record[field],suffix,record))
        outcomes[key]=out;comparisons[key]=dict(candidate=case,new_successes=out['successes'],reference_successes=ref['successes'],paired=paired(ref['episode_successes'],out['episode_successes']))
    def verify(item):
        remote,path,digest,suffix,r=item;get(remote,path,digest)
        if suffix=='mp4':assert frame_count(path)==r['video_frames']==r['steps']+1
        else:
            with np.load(path) as trace:
                assert len(trace['actions'])==r['steps']<=400 and np.isfinite(trace['actions']).all() and np.abs(trace['actions']).max()<=1.000001
                assert bool(trace['success'].any())==r['success'] and array_sha256(trace['states'][0])==r['initial']['state']
                assert trace['input_rgb_sha256'][0].decode()==r['initial']['rgb']
        return dict(volume_path=remote,sha256=digest,bytes=path.stat().st_size)
    with ThreadPoolExecutor(4) as pool:verified=list(pool.map(verify,files))
    rankings={}
    for arm in ARMS:
        rows=[]
        for number,execute in ((60,5),(90,5),(120,5),(120,2),(120,1)):
            values=[previous['outcomes'][f'{arm}_validation_{seed}']['successes'] if (number,execute)==(120,5) else outcomes[f'{arm}_p{number}_e{execute}_s{seed}']['successes'] for seed in SEEDS]
            rows.append(dict(arm=arm,pass_number=number,execute=execute,scores=values,mean_successes=float(np.mean(values)),reused_reference=(number,execute)==(120,5)))
        rankings[arm]=sorted(rows,key=lambda r:(-r['mean_successes'],not r['reused_reference'],-r['execute'],-r['pass_number']))
    atomic_json(EV/'comparison.json',dict(status='passed',checked_at=utc_now(),outcomes=outcomes,comparisons=comparisons,validation_rankings=rankings,
        verified_files=verified,new_rollouts=480,reused_reference_rollouts=120,unique_validation_starts=30,new_training_updates=0,test_evaluated=False,
        original_comparison_sha256=file_sha256(OLD/'comparison.json'),resource_proxy_usd_not_invoice=sum(read(p)['resource_proxy_usd_not_invoice'] for p in EV.glob('compute_*.json'))))

def report():
    (EXP/'figures').mkdir(parents=True,exist_ok=True)
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from scripts.rich.report_coverage import inference_gif
    d=read(EV/'comparison.json');old=read(OLD/'comparison.json');methods=[];rows=[];videos={}
    for seed in SEEDS:
        for arm in ARMS:
            for number,execute in ((60,5),(90,5),(120,5),(120,2),(120,1)):
                case=dict(arm=arm,pass_number=number,execute=execute,flow_seed=seed);key=f'{candidate_key(case)}_s{seed}';reused=(number,execute)==(120,5)
                out=old['outcomes'][f'{arm}_validation_{seed}'] if reused else d['outcomes'][key]
                methods.append(dict(key=key,**case,reused_reference=reused,name=f'{arm} · p{number} · exec{execute} · noise{seed}'+(' · reused' if reused else ''),successes=out['successes']))
    ids=[r['episode_id'] for r in d['outcomes']['vanilla_p60_e5_s70007']['records']];VIEWER.mkdir(parents=True,exist_ok=True)
    for i,episode in enumerate(ids):
        attempts=[]
        for m in methods:
            key=f"{m['arm']}_validation_{m['flow_seed']}" if m['reused_reference'] else m['key']
            record=(old['outcomes'] if m['reused_reference'] else d['outcomes'])[key]['records'][i]
            source=(ROOT.parent/'artifacts/square' if m['reused_reference'] else ART)/'videos'/key/(episode+'.mp4');assert file_sha256(source)==record['video_sha256']
            relative=f"agent/{m['key']}/{episode}.mp4";target=VIEWER/relative;target.parent.mkdir(parents=True,exist_ok=True)
            if not target.exists():shutil.copyfile(source,target)
            assert file_sha256(target)==record['video_sha256'];videos[relative]=dict(sha256=record['video_sha256'],reused_reference=m['reused_reference'])
            attempts.append(dict(video=relative,success=record['success'],source_sha256=record['video_sha256']))
        rows.append(dict(episode=episode,attempts=attempts))
    finding='Checkpoint and cadence comparisons:480 new validation attempts plus120 reused pass120/exec5 references. All candidates retained; no automatic checkpoint promotion.'
    data=dict(methods=methods,rows=rows,partition='validation',finding=finding,scope='Square validation:30 shared starts at two noise seeds, one original training pair. Cadence changes the physical time of replans; matching draw indices are not matching physical steps. No TEST rerun.')
    atomic_json(VIEWER/'data.json',data);(VIEWER/'data.js').write_text('window.RECOVERY_DATA = '+json.dumps(data)+';\n')
    template=(ROOT/'scripts/rich/square_viewer.html').read_text().replace('Square: vanilla versus relative-location supervision','Square: checkpoints and feedback frequency')
    template=template.replace("m.arm==='location'&&m.flow_seed===DATA.methods[0].flow_seed","m.arm===DATA.methods[0].arm&&m.pass_number===120&&m.execute===5&&m.flow_seed===DATA.methods[0].flow_seed")
    (VIEWER/'index.html').write_text(template);atomic_json(VIEWER/'manifest.json',dict(status='passed',videos=videos))
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.spines.top':False,'axes.spines.right':False})
    fig,axes=plt.subplots(1,2,figsize=(14,5.6));fig.subplots_adjust(top=.8,bottom=.25,wspace=.2)
    specs=((60,5),(90,5),(120,5),(120,2),(120,1))
    for ax,arm in zip(axes,ARMS):
        indexed={(r['pass_number'],r['execute']):r for r in d['validation_rankings'][arm]}
        for j,seed in enumerate(SEEDS):
            values=[indexed[spec]['scores'][j] for spec in specs];bars=ax.bar(np.arange(5)+(j-.5)*.35,values,.35,color=('#42657e','#c47a20')[j],label=f'Noise{seed}');ax.bar_label(bars,padding=3)
        ax.set(title=arm.title(),xticks=np.arange(5),xticklabels=[f'p{p}\nexec{e}'+('\nreused' if (p,e)==(120,5) else '') for p,e in specs],ylabel='Completed tasks /30',ylim=(0,34));ax.grid(axis='y',alpha=.15);ax.set_axisbelow(True);ax.legend(frameon=False)
    fig.suptitle('Measured validation task completion · fixed checkpoint and feedback candidates',fontsize=15)
    fig.text(.05,.04,'No fits or TEST reruns. Checkpoint changes keep exec5; feedback changes keep pass120. The same30 starts\nare reused at both seeds. One training initialization; validation ranking is exploratory and not independent confirmation.',fontsize=10)
    figure=EXP/'figures/square_score_success.png';fig.savefig(figure,dpi=160);plt.close(fig)
    gif=EXP/'figures/square_score_first_validation.gif';inference_gif(VIEWER/rows[0]['attempts'][0]['video'],VIEWER/rows[0]['attempts'][2]['video'],gif,'Pass60 exec5 - new','Pass120 exec5 - reused')
    table='\n'.join(f"| {key} | {r['new_successes']}/30 | {r['reference_successes']}/30 | {r['paired']['gained']} | {r['paired']['lost']} | {r['paired']['net']:+d} |" for key,r in d['comparisons'].items())
    leaders='; '.join(f"{arm}: pass{d['validation_rankings'][arm][0]['pass_number']}, exec{d['validation_rankings'][arm][0]['execute']}, scores{d['validation_rankings'][arm][0]['scores']}" for arm in ARMS)
    report_path=EXP/'SQUARE_SCORE_REPORT.md';report_path.write_text('# Square: checkpoint and feedback candidates\n\nAll480 declared new validation attempts completed;120 original pass120/exec5 recordings are reused. No training or TEST rerun.\n\n'
        '![Measured success](figures/square_score_success.png)\n\nExploratory per-arm validation ranking: '+leaders+'. Ranking averages both seeds; ties retain the original reference, then fewer replans, then later checkpoint. No automatic promotion or test claim follows.\n\n'
        '| Candidate | New | Pass120/exec5 reused | Gained | Lost | Net |\n|---|---:|---:|---:|---:|---:|\n'+table+'\n\n'
        'Six checkpoint hashes/configs were locked after strict native loading and reproduction of all4,390 offline validation decision points per checkpoint. The new five-action policy adapter produced exact original actions/noise/proposals on32 TRAIN images; shorter execution buffers and replan counts passed checks. All480 numeric/video recordings are reconciled against recorded success, frame counts, source hashes and initial state/RGB/controller/hidden fields. Policy noise uses the original episode/decision-index seeds. With changed cadence, equal decision indices occur at different physical times; no action/noise equality at every physical step is claimed.\n\n'
        'The first remote CPU controller was preempted by Modal after the audit and first scored batch. Its exclusive-start guard stopped the automatic restart. A local supervisor retained the completed stages. A later workspace restart interrupted that supervisor after300 episodes; a restartable cloud controller retained all300 and finished only the six remaining batches. No completed or partially scored stage was retried. The cloud report export failed on a missing figures directory after all ML work finished; workspace readback created that directory and regenerated reports using saved results only. Original failures, sources and child-call receipts are preserved.\n\n[Watch all600 recordings, including reused references](http://127.0.0.1:4190/)\n\n![First fixed validation case](figures/square_score_first_validation.gif)\n\n'
        'The same30 validation starts are reused at two noise seeds and across many candidate settings; they are not independent datasets or training replicas. Candidate tuning can overfit this validation set. Original Square TEST has already been opened and is not used for this selection; Tool Hang TEST remains sealed. A reproducible improvement needs independent training replication and separately frozen final confirmation. All unfavorable outcomes are retained. Native400-action budgets and8 flow steps are unchanged.\n\n'
        f"Requested-function resource proxy${d['resource_proxy_usd_not_invoice']:.3f}, not invoice; startup/build/storage/egress and unrecovered preempted remote-controller cost excluded. [Fixed protocol](SQUARE_SCORE_RUN.md); evidence under `evidence/modal/{RUN_ID}/`. Bulky videos, numeric streams and source checkpoints remain outside Git on dedicated LeWAM storage. Semantic teacher and verified corrective actions remain separate gated work; RLM resources untouched.\n")
    atomic_json(EV/'report_build.json',dict(status='passed',report_sha256=file_sha256(report_path),figures={p.name:file_sha256(p) for p in (figure,gif)},viewer=str(VIEWER)))
