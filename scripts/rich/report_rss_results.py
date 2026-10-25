"""Verify confirmation artifacts and report every locked arm, including regressions."""
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import argparse,json,shutil,subprocess,sys
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
import numpy as np
from lewam.rich_supervision.rss_study import output_root,RUN_ID
from lewam.rich_supervision.rss_fitting import *
from lewam.rich_supervision.rss_metrics import compare_policies,case_interval
from lewam.rich_supervision.square_corrections import verify_rollout_trace,scene
from lewam.rich_supervision.provenance import atomic_json,file_sha256,utc_now


def main():
    import h5py
    from lewam.rich_supervision.square_runtime import SquareRuntime
    from scripts.rich.qualify_square_corrections import restore_reference
    from lewam.rich_supervision.square import DATASET_SHA256
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--storage',type=Path,required=True);a=p.parse_args()
    root=output_root(a.storage);lock=json.loads((root/'final_lock.json').read_text());assert lock['status']=='locked'
    partition=json.loads((root/EVALUATION_DIR/'confirmation.json').read_text());ids=[r['episode_id'] for r in partition['records']]
    results={};records={};verified=[];out=root/'publication';out.mkdir(parents=True,exist_ok=True)
    viewer=out/'viewer';viewer.mkdir(exist_ok=True);(viewer/'media').mkdir(exist_ok=True);methods=[];viewer_outcomes={}
    for key,model in lock['models'].items():
        results[key]=[]
        for noise in CONFIRMATION_NOISE:
            case=f"confirmation_{key}_p{model['passes']}_n{noise}";directory=root/'evaluations'/case
            result=json.loads((directory/'outcome.json').read_text());assert result['status']=='passed' and result['checkpoint_sha256']==model['checkpoint_sha256']
            assert [r['episode_id'] for r in result['records']]==ids
            results[key].append([r['success'] for r in result['records']]);records[(key,noise)]=(directory,result)
            method=key+'_n'+str(noise);media=viewer/'media'/method;media.mkdir(exist_ok=True)
            def verify_record(record):
                ep=record['episode_id'];trace=directory/(ep+'.npz');video=directory/(ep+'.mp4')
                assert file_sha256(trace)==record['trace_sha256'] and file_sha256(video)==record['video_sha256']
                with np.load(trace) as t:
                    verify_rollout_trace(t,record);assert np.array_equal(t['states'][1:],t['post_states'][:-1])
                probe=json.loads(subprocess.check_output(['ffprobe','-v','error','-threads','1','-select_streams','v:0','-count_frames',
                    '-show_entries','stream=nb_read_frames','-of','json',str(video)],text=True,timeout=30))['streams'][0]
                assert int(probe['nb_read_frames'])==record['video_frames']==record['steps']+1
                shutil.copyfile(video,media/(ep+'.mp4'))
                assert file_sha256(media/(ep+'.mp4'))==record['video_sha256']
                return dict(case=case,episode_id=ep,trace_sha256=record['trace_sha256'],video_sha256=record['video_sha256'])
            with ThreadPoolExecutor(max_workers=4) as pool:verified.extend(pool.map(verify_record,result['records']))
            atomic_json(root/'report_verification_progress.json',dict(stage='numeric_video_validation',verified_recordings=len(verified),target=1900,updated_at=utc_now()))
            print(json.dumps(dict(stage='numeric_video_validation',verified_recordings=len(verified),target=1900)),flush=True)
            arm=key.split('_')[0] if key!='frozen' else 'frozen'
            labels=dict(A='Reset corrections',B='Progress corrections',C='Reset + preservation',D='Progress + preservation',ordinary='Ordinary continuation',balanced='Intervention-balanced continuation',frozen='Frozen source')
            seed=None if key=='frozen' else int(key.split('_')[1][1:])
            label=labels[arm]+('' if seed is None else f' · fit{seed}')+f' · noise{CONFIRMATION_NOISE.index(noise)+1}'
            methods.append(dict(key=method,label=label,arm=arm,fit_seed=seed,noise_seed=noise,reused=False))
            viewer_outcomes[method]={r['episode_id']:r['success'] for r in result['records']}
    # Group by initialization: one simulator reset per XML, then all saved final states.
    source=a.storage/'datasets/square/ph/demo_v15.hdf5';assert file_sha256(source)==DATASET_SHA256
    with h5py.File(source,'r') as h:metadata=json.loads(h['data'].attrs['env_args'])
    runtime=SquareRuntime(metadata);native_checks=0
    try:
        for item in partition['records']:
            xml=(root/EVALUATION_DIR/item['xml_file']).read_text();state=np.load(root/EVALUATION_DIR/item['state_file'])
            runtime.reset(xml,state);task=runtime.env.env
            for directory,result in records.values():
                record=next(r for r in result['records'] if r['episode_id']==item['episode_id'])
                with np.load(directory/(item['episode_id']+'.npz')) as t:
                    restore_reference(task,t['post_states'][-1]);assert scene(task)['success']==record['success'];native_checks+=1
            atomic_json(root/'report_verification_progress.json',dict(stage='native_final_state_validation',verified_recordings=len(verified),native_final_checks=native_checks,target=1900,updated_at=utc_now()))
            print(json.dumps(dict(stage='native_final_state_validation',native_final_checks=native_checks,target=1900)),flush=True)
    finally:runtime.close()
    frozen=np.asarray(results['frozen'],bool).T;metrics={};arrays={}
    weight=lock['selection']['preservation_weight']
    for arm in ARMS:
        values=np.asarray([np.asarray(results[fit_key(arm,seed,weight if arm in ('C','D') else 0)],bool).T for seed in FIT_SEEDS])
        arrays[arm]=values;metrics[arm]=compare_policies(values,frozen)
    progress=((arrays['B'].astype(float)-arrays['A'])+(arrays['D'].astype(float)-arrays['C']))/2
    preservation=((arrays['C'].astype(float)-arrays['A'])+(arrays['D'].astype(float)-arrays['B']))/2
    interaction=(arrays['D'].astype(float)-arrays['C'])-(arrays['B'].astype(float)-arrays['A'])
    factorial={}
    for name,values in [('progress',progress),('preservation',preservation),('interaction',interaction)]:
        per_case=values.mean((0,2));factorial[name]=dict(effect=float(per_case.mean()),case_interval=case_interval(per_case),inferential_claim='exploratory, not multiplicity-adjusted')
    atomic_json(out/'results.json',dict(status='passed',lock_sha256=file_sha256(root/'final_lock.json'),
        frozen_success=float(frozen.mean()),arms=metrics,factorial=factorial,verified_recordings=len(verified),native_final_checks=native_checks,
        independent_initializations=len(ids),independent_pretraining_checkpoints=1,continuation_seeds=FIT_SEEDS,
        primary='D minus frozen',positive_target_met=metrics['D']['meets_locked_positive_target'],automatic_model_promotion=False))
    atomic_json(out/'artifact_checks.json',verified)
    atomic_json(viewer/'viewer.json',dict(episodes=ids,methods=methods,outcomes=viewer_outcomes))
    shutil.copyfile(ROOT/'scripts/rich/rss_inference.html',viewer/'index.html')
    fig,ax=plt.subplots(figsize=(9,4.5),layout='constrained');labels=['Frozen']+list(ARMS)
    values=[float(frozen.mean())]+[metrics[k]['success'] for k in ARMS]
    ax.bar(labels,np.asarray(values)*100,color=['#777777']+['#176f9b']*len(ARMS))
    ax.set(ylim=(0,107),yticks=np.arange(0,101,20),ylabel='Native task completion (%)',title='Fresh locked confirmation: one pretrained source, three continuation seeds')
    for i,v in enumerate(values):ax.text(i,v*100+1,f'{v:.1%}',ha='center')
    ax.spines[['top','right']].set_visible(False);fig.savefig(out/'success.png',dpi=170);fig.savefig(out/'success.pdf');plt.close(fig)
    lines=['# RSS controlled continuation results','',f"Frozen completion: {float(frozen.mean()):.1%}. Primary D−frozen: {metrics['D']['difference']*100:+.1f} percentage points.",
        '', '![Locked confirmation](success.png)','', '| Arm | Completion | Difference from frozen | Paired95% case interval |','|---|---:|---:|---:|']
    for arm,m in metrics.items():
        ci=m['paired_95percent_case_interval'];lines.append(f"| {arm} | {m['success']:.1%} | {m['difference']*100:+.1f}pp | [{ci[0]*100:+.1f}, {ci[1]*100:+.1f}]pp |")
    lines+=['','All arms and losses are reported. Each paired interval conditions on the fitted policies, with complete fit/noise outcomes clustered by initialization. Three continuation seeds share one pretrained checkpoint; no independent-pretraining robustness is established. Secondary factorial intervals are exploratory. No automatic promotion or claim of RSS acceptance.','',
        f"Verified {len(verified)} numeric/video recordings and {native_checks} restored native final outcomes. Primary target met: {metrics['D']['meets_locked_positive_target']}. Raw source/hash/checkpoints remain in dedicated LeWAM Volume."]
    (out/'RSS_RESULTS_REPORT.md').write_text('\n'.join(lines)+'\n')
    atomic_json(out/'archive_manifest.json',{str(p.relative_to(out)):dict(sha256=file_sha256(p),bytes=p.stat().st_size) for p in out.rglob('*') if p.is_file() and p.name!='archive_manifest.json'})
    atomic_json(root/'report_verification_progress.json',dict(stage='complete',verified_recordings=len(verified),native_final_checks=native_checks,target=1900,updated_at=utc_now()))
    print(json.dumps(dict(status='passed',recordings=len(verified),primary_target_met=metrics['D']['meets_locked_positive_target'])),flush=True)


if __name__=='__main__':main()
