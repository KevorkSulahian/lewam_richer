"""Extend the immutable ordinary/recovery cache with independently verified sources."""
from pathlib import Path
import argparse
import hashlib
import json
import sys
import time
import numpy as np
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
from lewam.rich_supervision.preservation_study import RUN_ID,LOCATION_RUN
from lewam.rich_supervision.recovery_location import action_windows,tail_encode,make_head,pass_order,trainable
from lewam.rich_supervision.provenance import atomic_json,file_sha256


def main():
    import torch
    from lewam.eval.loaders import load_lewam
    from lewam.rich_supervision.finetuning import SOURCE_POLICY,SOURCE_SHA256
    from lewam.rich_supervision.reproducibility import atomic_torch_save,rng_scope,state_hash
    from lewam.rich_supervision.recovery import restore_native_contact_state
    from lewam.rich_supervision.task_supervision import snapshot
    from lewam.rich_supervision.replay import seeded_base_initializer
    from scripts.train_lewam import _IMG_MEAN,_IMG_STD
    from scripts.rich.train_recovery_location import configure
    from robosuite.environments.base import MujocoEnv
    from lewam.envs.robomimic_gc_env import RoboMimicGCEnv
    configure();p=argparse.ArgumentParser(description=__doc__);p.add_argument('--storage',type=Path,required=True);args=p.parse_args()
    tick=time.monotonic();root=args.storage/'results/rich_supervision/modal'/RUN_ID;out=root/'prepared';out.mkdir(exist_ok=False)
    verified=json.loads((root/'source_verification.json').read_text());assert verified['status']=='passed' and verified['gate']['passed']
    old=args.storage/'results/rich_supervision/modal'/LOCATION_RUN/'recovery_location/prepared';base=json.loads((old/'summary.json').read_text());assert base['status']=='passed'
    for name,digest in base['files'].items():assert file_sha256(old/name)==digest
    episodes=json.loads((old/'episodes.json').read_text());old_ids={e['identity'] for e in episodes};new=[r for r in verified['accepted'] if r['label'] not in old_ids]
    assert new and len({r['episode_id'] for r in verified['accepted']})>=20
    policy,config=load_lewam(SOURCE_POLICY);policy=policy.cuda().eval().requires_grad_(False)
    assert file_sha256(args.storage/'checkpoints'/SOURCE_POLICY/'lewam_best.pt')==SOURCE_SHA256
    prefix=np.load(old/'frozen_trunk.npy',mmap_mode='r');original=np.load(old/'teacher_features.npy')
    with np.load(old/'targets.npz') as targets:actions=[targets['actions']];geometry=[targets['geometry']]
    total=len(prefix)+sum(r['steps']-3 for r in new);cache=np.lib.format.open_memmap(out/'frozen_trunk.npy',mode='w+',dtype=np.float32,shape=(total,*prefix.shape[1:]))
    for start in range(0,len(prefix),1024):
        end=min(start+1024,len(prefix));cache[start:end]=prefix[start:end]
    features=np.empty((total,192),np.float32);features[:len(prefix)]=original
    mean=np.asarray(config['action_mean'],np.float32);std=np.asarray(config['action_std'],np.float32)
    cursor=len(prefix);alignment=[];displacements=[]
    import random
    random.seed(73000);np.random.seed(73000);MujocoEnv.__init__=seeded_base_initializer(MujocoEnv.__init__,lambda:0,73000)
    env=RoboMimicGCEnv(str(ROOT/'assets/robomimic_toolhang_env_meta.json'))
    for row in new:
        path=Path(row['trace_path']);assert file_sha256(path)==row['trace_sha256']
        with np.load(path) as trace:
            env.set_state(trace['start_state']);task=env.env.env;initial=task.sim.data.site_xpos[env._eef_site].copy()
            frames=np.concatenate([trace['rgb'][4:],trace['post_final_rgb'][None]]);states=np.concatenate([trace['states'][4:],trace['post_final_state'][None]])
            count=len(frames);positions=[];fixed={0,count//2,count-1}
            for i,state in enumerate(states):
                restore_native_contact_state(task,state);positions.append(snapshot(task)[0]);assert np.array_equal(state,env.env.get_state()['states'])
                if i==0:
                    displacement=float(np.linalg.norm(task.sim.data.site_xpos[env._eef_site]-initial));assert abs(displacement-row['disturbance_eef_displacement_m'])<1e-10 and displacement>=.005
                    displacements.append(dict(label=row['label'],measured_m=displacement,recorded_m=row['disturbance_eef_displacement_m']))
                if i in fixed:
                    rendered=np.ascontiguousarray(env.render());mae=float(np.abs(rendered.astype(float)-frames[i]).mean())
                    alignment.append(dict(label=row['label'],frame=i,mae_255=mae));assert mae<=1.
            geometry.append(np.asarray(positions,np.float32));raw=trace['actions'][4:].astype(np.float32)
            actions.append(np.concatenate([(raw-mean)/std,np.zeros((1,7),np.float32)]))
            with torch.no_grad():
                for start in range(0,count,128):
                    images=torch.from_numpy(frames[start:start+128].copy()).permute(0,3,1,2).cuda().float()/255
                    images=(images-_IMG_MEAN.cuda())/_IMG_STD.cuda();middle=policy.encoder.trunk[:7](policy.encoder.crop(images))
                    n=len(images);cache[cursor+start:cursor+start+n]=middle.cpu().numpy();features[cursor+start:cursor+start+n]=tail_encode(policy.encoder,middle).cpu().numpy()
            episodes.append(dict(identity=row['label'],partition='recovery',image_offset=cursor,frame_count=count));cursor+=count
            print(json.dumps(dict(prepared_recovery=row['label'],frames=count,total_frames=cursor)),flush=True)
    env.close();assert cursor==total;cache.flush()
    # Exact prefix reuse, checked without materializing the whole cache in memory.
    for start in range(0,len(prefix),1024):
        end=min(start+1024,len(prefix));assert np.array_equal(cache[start:end],prefix[start:end])
    assert np.array_equal(features[:len(prefix)],original)
    atomic_json(out/'alignment.json',alignment);atomic_json(out/'displacement_checks.json',displacements)
    np.save(out/'teacher_features.npy',features);np.savez(out/'targets.npz',actions=np.concatenate(actions),geometry=np.concatenate(geometry))
    atomic_json(out/'episodes.json',episodes)
    windows=action_windows([e for e in episodes if e['partition']!='validation']);validation=action_windows([e for e in episodes if e['partition']=='validation'])
    assert len(windows['current'])==56729+verified['accepted_action_rows']
    assert len({e['identity'] for e in episodes if e['partition']=='train'})==120
    for name,data in [('windows',windows),('validation_windows',validation)]:np.savez(out/f'{name}.npz',**{k:v for k,v in data.items() if k!='identities'})
    atomic_json(out/'row_identities.json',windows['identities'])
    # Same-batch native output/gradient parity, including an update, fixed tolerances.
    split=json.loads((args.storage/'q/q-prepare-20261019-v4/split.json').read_text());first=next(r for r in split['episodes'] if r['episode_id']==split['partitions']['train'][0])
    pixels=np.load(args.storage/'decomp/toolhang/pixels.npy',mmap_mode='r')
    sample=torch.from_numpy(np.array(pixels[first['offset']:first['offset']+128])).cuda().float()/255;sample=(sample-_IMG_MEAN.cuda())/_IMG_STD.cuda()
    for name,param in policy.named_parameters():param.requires_grad_(trainable(name))
    parameters=[p for p in policy.encoder.parameters() if p.requires_grad];optim=torch.optim.SGD(parameters,lr=1e-6);parity=[]
    for iteration in range(2):
        full=policy.encode(sample);cached=tail_encode(policy.encoder,torch.from_numpy(np.array(cache[:128])).cuda())
        torch.testing.assert_close(full,cached,rtol=1e-5,atol=1e-6)
        g1=torch.autograd.grad(full.square().mean(),parameters);g2=torch.autograd.grad(cached.square().mean(),parameters)
        for a,b in zip(g1,g2):torch.testing.assert_close(a,b,rtol=2e-4,atol=2e-6)
        parity.append(dict(iteration=iteration,output_max_error=float((full-cached).abs().max()),gradient_max_error=max(float((a-b).abs().max()) for a,b in zip(g1,g2))))
        optim.zero_grad();tail_encode(policy.encoder,torch.from_numpy(np.array(cache[:128])).cuda()).square().mean().backward();optim.step()
    atomic_json(out/'native_parity.json',dict(status='passed',checks=parity,old_prefix_and_original_features_exact=True))
    del policy,optim,sample;torch.cuda.empty_cache()
    with rng_scope(7,'cuda'):head=make_head().cuda()
    opt=torch.optim.AdamW(head.parameters(),lr=1e-3,weight_decay=1e-4);z=torch.from_numpy(features).cuda();target=torch.from_numpy(np.concatenate(geometry)).cuda()
    current=windows['current'];warm=[]
    for epoch in range(5):
        order=pass_order(len(current),epoch);loss_sum=0.
        for start in range(0,len(order),64):
            ix=torch.as_tensor(current[order[start:start+64]],device='cuda');opt.zero_grad(set_to_none=True)
            loss=torch.nn.functional.smooth_l1_loss(head(z[ix]),target[ix]);loss.backward();opt.step();loss_sum+=float(loss.detach())*len(ix)
        warm.append(dict(pass_number=epoch+1,examples=len(order),loss=loss_sum/len(order)))
    atomic_torch_save(head.state_dict(),out/'warm_head.pt');atomic_json(out/'warm_head_history.json',warm)
    files=['frozen_trunk.npy','teacher_features.npy','targets.npz','episodes.json','windows.npz','validation_windows.npz','row_identities.json','warm_head.pt']
    atomic_json(out/'summary.json',dict(status='passed',run_id=RUN_ID,files={n:file_sha256(out/n) for n in files},train_action_rows=len(current),
        ordinary_action_rows=56729,recovery_action_rows=verified['accepted_action_rows'],ordinary_episodes=120,recovery_episodes=len(verified['accepted']),
        recovery_source_demos=len(verified['gate']['successful_training_demos']),validation_action_rows=len(validation['current']),
        source_checkpoint_sha256=SOURCE_SHA256,split_sha256=split['sha256'],parent_preparation_sha256=file_sha256(old/'summary.json'),
        source_verification_sha256=file_sha256(root/'source_verification.json'),warm_head_state_sha256=state_hash(head.state_dict()),
        source_sha256=file_sha256(Path(__file__)),seconds=time.monotonic()-tick,test_labels_generated=False))


if __name__=='__main__':main()
