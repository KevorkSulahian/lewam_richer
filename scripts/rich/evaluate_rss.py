"""Single-use native rollouts on the frozen fresh development/confirmation sets."""
from pathlib import Path
from types import SimpleNamespace
import argparse,json,os,subprocess,sys,time
os.environ['CUBLAS_WORKSPACE_CONFIG']=':4096:8'
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
import numpy as np
from lewam.rich_supervision.rss_study import output_root,RUN_ID
from lewam.rich_supervision.rss_fitting import fit_key,DURATIONS,EVALUATION_DIR
from lewam.rich_supervision.square_corrections import source_root,SOURCE_SHA,CONFIG_SHA
from lewam.rich_supervision.square import array_hash,DATASET_SHA256
from lewam.rich_supervision.provenance import atomic_json,file_sha256,utc_now


def main():
    import h5py,torch
    from lewam.models.lewam import build_model
    from lewam.rich_supervision.square_training import configure
    from lewam.rich_supervision.square_runtime import SquareRuntime
    from lewam.rich_supervision.square_policy import make_policy,policy_pixels
    from lewam.rich_supervision.replay import array_sha256
    from scripts.rich.diagnose_replay import controller_values,HIDDEN
    from lewam.rich_supervision.rss_gates import require_fitting
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--storage',type=Path,required=True)
    p.add_argument('--fit-key',required=True);p.add_argument('--passes',type=int,required=True)
    p.add_argument('--partition',choices=['development','confirmation'],required=True);p.add_argument('--flow-seed',type=int,required=True)
    a=p.parse_args();require_fitting(a.storage)
    from lewam.rich_supervision.rss_evaluation_recovery import require_renderer
    renderer_sha=require_renderer(a.storage)
    root=output_root(a.storage);fresh=root/EVALUATION_DIR
    renderer_manifest_path=root/'evaluation-repair-v1/native-renderer-v1/manifest.json'
    native_reference=json.loads(renderer_manifest_path.read_text());native_images={r['episode_id']:r for r in native_reference['records']}
    manifest=json.loads((fresh/'manifest.json').read_text());partition_path=fresh/(a.partition+'.json')
    assert file_sha256(partition_path)==manifest['partitions'][a.partition]
    if a.partition=='confirmation':
        lock=json.loads((root/'final_lock.json').read_text());assert lock['status']=='locked'
        assert lock['evaluation_manifest_sha256']==file_sha256(fresh/'manifest.json')
        assert lock['renderer_backend']=='egl' and lock['renderer_manifest_sha256']==file_sha256(renderer_manifest_path)
        assert lock['renderer_validation_sha256']==renderer_sha
        assert a.fit_key in lock['models'] and a.passes==lock['models'][a.fit_key]['passes']
    elif a.fit_key!='frozen':
        assert a.fit_key.split('_')[1]=='s7','Only declared development training seed'
    partition=json.loads(partition_path.read_text());assert a.flow_seed in partition['noise_seeds']
    if a.fit_key=='frozen':
        assert a.passes==0;checkpoint=source_root(a.storage);weights=checkpoint/'lewam_best.pt';expected=SOURCE_SHA
    else:
        arm,seed,weight=a.fit_key.split('_');assert fit_key(arm,int(seed[1:]),int(weight[1:]))==a.fit_key and a.passes in DURATIONS
        fit=json.loads((root/'fits'/a.fit_key/'summary.json').read_text());assert fit['status']=='passed'
        expected=fit['checkpoints'][str(a.passes)]
        checkpoint=a.storage/'checkpoints'/('rss_'+RUN_ID)/a.fit_key;weights=checkpoint/f'pass_{a.passes}.pt'
    assert file_sha256(weights)==expected and file_sha256(checkpoint/'lewam_config.json')==CONFIG_SHA
    if a.partition=='confirmation':assert expected==lock['models'][a.fit_key]['checkpoint_sha256']
    case=f'{a.partition}_{a.fit_key}_p{a.passes}_n{a.flow_seed}'
    out=root/'evaluations'/case;out.mkdir(parents=True,exist_ok=False)
    atomic_json(out/'invocation.json',dict(case_id=case,partition=a.partition,fit_key=a.fit_key,passes=a.passes,
        checkpoint_sha256=expected,config_sha256=CONFIG_SHA,initializations_sha256=file_sha256(partition_path),
        created_at=utc_now(),scored_retry_allowed=False,renderer='egl',renderer_validation_sha256=renderer_sha))
    configure();config=json.loads((checkpoint/'lewam_config.json').read_text());assert config['goal_type']=='none'
    model=build_model(config).cuda().eval();model.load_state_dict(torch.load(weights,map_location='cuda',weights_only=True),strict=True)
    noise=[];policy=make_policy(model,config,a.flow_seed,noise);dummy=SimpleNamespace(num_envs=1,action_space=SimpleNamespace(shape=(1,7)))
    source=a.storage/'datasets/square/ph/demo_v15.hdf5';assert file_sha256(source)==DATASET_SHA256
    with h5py.File(source,'r') as h:metadata=json.loads(h['data'].attrs['env_args'])
    runtime=SquareRuntime(metadata);rows=[];initialization_checks=[];tick=time.monotonic()
    try:
        for item in partition['records']:
            key=item['episode_id'];state=np.load(fresh/item['state_file']);xml=(fresh/item['xml_file']).read_text()
            assert array_hash(state)==item['initial_state_sha256'] and file_sha256(fresh/item['xml_file'])==item['xml_sha256']
            native_row=native_images[key]
            assert native_row['initial_state_sha256']==item['initial_state_sha256'] and native_row['xml_sha256']==item['xml_sha256']
            assert native_row['original_osmesa_rgb_sha256']==item['initial_rgb_sha256']
            image=runtime.reset(xml,state,seed=item['reset_seed'])
            controller={k:array_sha256(v) for k,v in controller_values(runtime).items()}
            hidden={k:array_sha256(np.asarray(getattr(runtime.env.env.sim.data,k))) for k in HIDDEN if hasattr(runtime.env.env.sim.data,k)}
            check=dict(episode_id=key,state_exact=np.array_equal(runtime.state(),state),state_max_error=float(np.abs(runtime.state()-state).max()),
                rgb_exact=array_hash(image)==native_images[key]['initial_rgb_sha256'],actual_rgb_sha256=array_hash(image),expected_rgb_sha256=native_images[key]['initial_rgb_sha256'],original_osmesa_rgb_sha256=item['initial_rgb_sha256'],
                controller_exact=controller==item['controller'],hidden_exact=hidden==item['hidden'])
            initialization_checks.append(check);atomic_json(out/'initialization_checks.json',initialization_checks)
            assert all(check[k] for k in ('state_exact','rgb_exact','controller_exact','hidden_exact')),check
            initial=dict(state=array_sha256(runtime.state()),rgb=array_hash(image),controller=controller,hidden=hidden)
            policy.set_env(dummy);policy.episode_id=key;policy.replans=0
            writer=subprocess.Popen(['ffmpeg','-v','error','-y','-f','rawvideo','-pix_fmt','rgb24','-s','224x224','-r','20','-i','pipe:0',
                '-an','-c:v','libx264','-preset','veryfast','-crf','22','-threads','1','-movflags','+faststart',str(out/(key+'.mp4'))],stdin=subprocess.PIPE)
            states=[];post=[];actions=[];raw=[];flags=[];images=[];writer.stdin.write(image.tobytes())
            try:
                for step in range(400):
                    proposed=np.asarray(policy.get_action(dict(pixels=policy_pixels(image),terminated=np.zeros(1,bool))))[0]
                    assert np.isfinite(proposed).all();executed=np.clip(proposed,-1,1).astype(np.float32)
                    states.append(runtime.state());raw.append(proposed.copy());actions.append(executed);images.append(array_hash(image))
                    image,success=runtime.step(executed);post.append(runtime.state());flags.append(success);writer.stdin.write(image.tobytes())
                    if success:break
            finally:writer.stdin.close();assert writer.wait(timeout=30)==0
            path=out/(key+'.npz');np.savez_compressed(path,states=np.asarray(states),post_states=np.asarray(post),actions=np.asarray(actions),
                raw_actions=np.asarray(raw),success=np.asarray(flags,bool),input_rgb_sha256=np.asarray(images,dtype='S64'))
            rows.append(dict(episode_id=key,success=any(flags),steps=len(flags),budget=400,initial=initial,
                trace_sha256=file_sha256(path),video_sha256=file_sha256(out/(key+'.mp4')),video_frames=len(flags)+1))
            atomic_json(out/'records.json',rows);atomic_json(out/'noise_trace.json',noise)
            print(json.dumps(dict(case=case,episode=key,success=any(flags),completed=len(rows))),flush=True)
    finally:runtime.close()
    atomic_json(out/'outcome.json',dict(status='passed',case_id=case,partition=a.partition,fit_key=a.fit_key,passes=a.passes,flow_seed=a.flow_seed,
        successes=sum(r['success'] for r in rows),episodes=len(rows),records=rows,checkpoint_sha256=expected,config_sha256=CONFIG_SHA,
        evaluation_manifest_sha256=file_sha256(fresh/'manifest.json'),initializations_sha256=file_sha256(partition_path),
        noise_sha256=file_sha256(out/'noise_trace.json'),renderer='egl',renderer_validation_sha256=renderer_sha,
        initialization_checks_sha256=file_sha256(out/'initialization_checks.json'),seconds=time.monotonic()-tick,old_test_access=False,new_training_updates=0))


if __name__=='__main__':main()
