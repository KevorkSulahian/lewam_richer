"""Frozen image-policy failures followed by independent TRAIN-only pose correction."""
from pathlib import Path
from types import SimpleNamespace
import argparse,json,os,sys,subprocess
os.environ['CUBLAS_WORKSPACE_CONFIG']=':4096:8'
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
import numpy as np
from lewam.rich_supervision.square_corrections import *
from lewam.rich_supervision.square import DATASET_SHA256,prepared_root,array_hash
from lewam.rich_supervision.provenance import atomic_json,file_sha256,utc_now
from scripts.rich.qualify_square_corrections import reference,attempt

def main():
    import torch,h5py
    from lewam.models.lewam import build_model
    from lewam.rich_supervision.square_runtime import SquareRuntime
    from lewam.rich_supervision.square_policy import make_policy,policy_pixels
    from lewam.rich_supervision.square_training import configure
    p=argparse.ArgumentParser();p.add_argument('--storage',type=Path,required=True);p.add_argument('--qualification',required=True);a=p.parse_args()
    root=output_root(a.storage);qualified=root/'qualification'/a.qualification
    assert json.loads((qualified/'gate.json').read_text())['passed']
    assert json.loads((qualified/'invocation.json').read_text())['controller_sha256']==controller_digest(),'Collection controller differs from qualified source'
    source=a.storage/'datasets/square/ph/demo_v15.hdf5';assert file_sha256(source)==DATASET_SHA256
    split=json.loads((prepared_root(a.storage)/'split.json').read_text());episodes=sorted(split['partitions']['train'])[:48]
    inventory={r['episode_id']:r for r in split['episodes']}
    out=root/'collection';out.mkdir(parents=True,exist_ok=True);control_dir=out/'controls';control_dir.mkdir(exist_ok=True)
    config_path=source_root(a.storage)/'lewam_config.json';weights=source_root(a.storage)/'lewam_best.pt'
    assert file_sha256(config_path)==CONFIG_SHA and file_sha256(weights)==SOURCE_SHA
    config=json.loads(config_path.read_text());configure();model=build_model(config).cuda().eval()
    model.load_state_dict(torch.load(weights,map_location='cuda',weights_only=True),strict=True)
    noise=json.loads((out/'noise_trace.json').read_text()) if (out/'noise_trace.json').exists() else [];policies={s:make_policy(model,config,s,noise) for s in SEEDS}
    dummy=SimpleNamespace(num_envs=1,action_space=SimpleNamespace(shape=(1,7)))
    controls=[r for r in json.loads((qualified/'records.json').read_text()) if r['kind']=='control']
    for r in controls:r['path']=str(qualified/(r['episode_id']+'_control.npz'))
    if (out/'controls.json').exists():controls=json.loads((out/'controls.json').read_text())
    records=json.loads((out/'records.json').read_text()) if (out/'records.json').exists() else []
    atomic_json(out/'invocation.json',dict(created_at=utc_now(),episodes=episodes,seeds=SEEDS,source_sha256=SOURCE_SHA,
        normalization_config_sha256=CONFIG_SHA,qualification_gate_sha256=file_sha256(qualified/'gate.json'),takeover_step=TAKEOVER_STEP,
        learned_policy_inputs='images only',corrector_inputs='privileged simulator poses, TRAIN collection only',test_access=False))
    with h5py.File(source,'r') as h:
        runtime=SquareRuntime(json.loads(h['data'].attrs['env_args']))
        try:
            for ordinal,episode in enumerate(episodes):
                ref,xml,initial=reference(runtime,h['data'][episode]);np.savez_compressed(out/f'{episode}_reference.npz',**ref)
                if not any(r['episode_id']==episode for r in controls):
                    marker=control_dir/(episode+'_started.json');assert not marker.exists(),'Incomplete control attempt retained; do not overwrite'
                    atomic_json(marker,dict(created_at=utc_now(),episode_id=episode))
                    c=attempt(runtime,ref,xml,initial,control_dir,episode,'control',ordinal);c['path']=str(control_dir/(episode+'_control.npz'));controls.append(c)
                atomic_json(out/'controls.json',controls)
                for seed in SEEDS:
                    if any(r['episode_id']==episode and r['flow_seed']==seed for r in records):continue
                    key=f'{episode}_s{seed}';path=out/key
                    marker=out/(key+'_started.json');assert not marker.exists(),'Incomplete natural attempt retained; do not overwrite'
                    atomic_json(marker,dict(created_at=utc_now(),episode_id=episode,flow_seed=seed))
                    image=runtime.reset(xml,initial);task=runtime.env.env
                    assert array_hash(image)==inventory[episode]['initial_rgb_sha256'],'Frozen TRAIN initialization RGB changed'
                    policy=policies[seed];policy.set_env(dummy);policy.episode_id=episode;policy.replans=0
                    pixels=[image];states=[];post=[];actions=[];raw_actions=[];flags=[];telemetry=[];takeover=None
                    z=float(scene(task)['nut'][2,3]);raised=False;ever_success=False;corrector=None;streak=0
                    for step in range(HORIZON):
                        if step==TAKEOVER_STEP:
                            if raised or ever_success:break
                            takeover=step;corrector=Corrector(ref)
                        if corrector is None:
                            raw=np.asarray(policy.get_action(dict(pixels=policy_pixels(image),terminated=np.zeros(1,bool))))[0]
                            assert np.isfinite(raw).all();action=np.clip(raw,-1,1).astype(np.float32);info=dict(phase='frozen_policy',open_ticks=0,retries=0)
                        else:action,info=corrector.action(task);raw=action.copy()
                        states.append(runtime.state());actions.append(action);raw_actions.append(raw.copy())
                        image,success=runtime.step(action);post.append(runtime.state());pixels.append(image);flags.append(success)
                        s=scene(task);height=float(s['nut'][2,3]-z);raised|=height>=.04;ever_success|=success
                        distance=float(np.linalg.norm(s['eef'][:3,3]-s['nut'][:3,3]))
                        info.update(native_success=success,native_grasp=s['grasp'],height=height,hand_distance=distance);telemetry.append(info)
                        valid=bool(corrector is not None and success and not s['grasp'] and corrector.open_ticks>=12 and distance>.08)
                        streak=streak+1 if valid else 0
                        if streak>=3 or (corrector is not None and corrector.retries>=3) or (corrector is None and success):break
                    np.savez_compressed(str(path)+'.npz',pixels=np.asarray(pixels),actions=np.asarray(actions),raw_actions=np.asarray(raw_actions),
                        states=np.asarray(states),post_states=np.asarray(post),success=np.asarray(flags))
                    atomic_json(str(path)+'.json',telemetry)
                    writer=subprocess.Popen(['ffmpeg','-v','error','-y','-f','rawvideo','-pix_fmt','rgb24','-s','224x224','-r','20','-i','pipe:0',
                        '-c:v','libx264','-threads','1','-pix_fmt','yuv420p',str(path)+'.mp4'],stdin=subprocess.PIPE)
                    try:
                        for frame in pixels:writer.stdin.write(frame.tobytes())
                    finally:writer.stdin.close();assert writer.wait(timeout=30)==0
                    record=dict(episode_id=episode,flow_seed=seed,takeover_step=takeover,eligible_failed_pickup=takeover is not None,
                        qualified_success=streak>=3,native_success=any(flags),steps=len(actions),path=str(path)+'.npz',
                        trace_sha256=file_sha256(str(path)+'.npz'),video_sha256=file_sha256(str(path)+'.mp4'),final=telemetry[-1])
                    records.append(record);atomic_json(out/'records.json',records);atomic_json(out/'noise_trace.json',noise)
                    print(json.dumps(record),flush=True)
        finally:runtime.close()
    assert len(records)==96 and len(controls)==48
    atomic_json(out/'summary.json',dict(status='passed',attempts=96,eligible=sum(r['eligible_failed_pickup'] for r in records),
        corrected=sum(r['qualified_success'] for r in records),records_sha256=file_sha256(out/'records.json'),controls_sha256=file_sha256(out/'controls.json')))
if __name__=='__main__':main()
