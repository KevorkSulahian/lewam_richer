"""Verified preparation and exact complete-pass recovery/location fine-tuning."""
from pathlib import Path
import argparse
import hashlib
import json
import os
import random
import sys
import time
import numpy as np
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
from lewam.rich_supervision.recovery_location import (RUN_ID,REFERENCE_RUN,ARMS,PASSES,BATCH_SIZE,
    action_windows,pass_order,check_coverage,tail_encode,trainable,make_head,location_metrics,location_anchor)
from lewam.rich_supervision.provenance import atomic_json,file_sha256
from lewam.rich_supervision.finetuning import SOURCE_POLICY,SOURCE_SHA256


def configure():
    import torch
    torch.set_num_threads(8);torch.set_num_interop_threads(4);torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark=False;torch.backends.cudnn.deterministic=True
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    random.seed(7);np.random.seed(7);torch.manual_seed(7);torch.cuda.manual_seed_all(7)


def build_cache(storage,out):
    import h5py
    import hdf5plugin
    import torch
    from PIL import Image
    from lewam.eval.loaders import load_lewam
    from lewam.rich_supervision.reproducibility import rng_scope,atomic_torch_save,state_hash
    from lewam.rich_supervision.splits import validate_split
    from lewam.rich_supervision.self_recovery import paired_gate,validate_trace
    from lewam.rich_supervision.recovery_fitting import qualifying_records
    from lewam.rich_supervision.recovery import restore_native_contact_state
    from lewam.rich_supervision.task_supervision import snapshot
    from lewam.rich_supervision.replay import seeded_base_initializer
    from scripts.train_lewam import _IMG_MEAN,_IMG_STD
    tick=time.monotonic();out.mkdir(parents=True,exist_ok=False)
    split_path=storage/'q/q-prepare-20261019-v4/split.json';split=json.loads(split_path.read_text());validate_split(split)
    assert split['sha256']=='80e191299d271c2cc6d1763e6199fbfab566afacb5bf8469a834fa95d5fbdc9e'
    assert file_sha256(storage/'datasets/toolhang.h5')==split['dataset_sha256']
    source=storage/'checkpoints'/SOURCE_POLICY;assert file_sha256(source/'lewam_best.pt')==SOURCE_SHA256
    policy,config=load_lewam(SOURCE_POLICY);policy=policy.cuda().eval().requires_grad_(False)
    assert (config['history_len'],config['history_stride'],config['num_actions_pred'],config['num_states_pred'],config['goal_type'])==(2,1,10,1,'none')
    assert policy.state_head=='mse' and policy.z_dim==192
    manifest=json.loads((ROOT/'experiments/rich_supervision/SELF_RECOVERY_FIT.json').read_text())
    verified_path=storage/manifest['verification_relative_path'];assert file_sha256(verified_path)==manifest['verification_sha256']
    verified=json.loads(verified_path.read_text());assert verified['status']=='passed' and paired_gate(verified['records'])['passed']
    accepted=qualifying_records(verified['records'])
    assert [[r['label'],r['trace_sha256']] for r in accepted]==manifest['accepted_traces']
    labels=storage/'results/rich_supervision/modal/coverage-duration-20261020-v1/coverage_duration/labels'
    label_manifest=json.loads((labels/'manifest.json').read_text())
    assert label_manifest['label_sha256']=='a590edba1f9f1e731e5c58e08b693bd6ff8b96813eb86d82735970d478f77e62'
    assert file_sha256(labels/'task_targets.npz')==label_manifest['label_sha256']
    fingerprint=json.loads((storage/'decomp/toolhang/source_fingerprint.json').read_text())
    pixel_path=storage/'decomp/toolhang/pixels.npy';assert file_sha256(pixel_path)==fingerprint['decoded_sha256']==label_manifest['decoded_pixels_sha256']
    pixels=np.load(pixel_path,mmap_mode='r');inventory={r['episode_id']:r for r in split['episodes']}
    images=[];actions=[];geometry=[];episodes=[];cursor=0
    mean=np.asarray(config['action_mean'],np.float32);std=np.asarray(config['action_std'],np.float32)
    def append(identity,partition,frames,target,positions):
        nonlocal cursor
        assert len(frames)==len(target)+1==len(positions)
        assert frames.dtype==np.uint8 and frames.shape[1:]==(3,224,224)
        assert positions.shape==(len(frames),15) and np.isfinite(positions).all()
        target=np.asarray(target,np.float32)
        images.append(frames);actions.append(np.concatenate([(target-mean)/std,np.zeros((1,7),np.float32)]))
        geometry.append(positions);episodes.append(dict(identity=identity,partition=partition,image_offset=cursor,frame_count=len(frames)))
        cursor+=len(frames)
    with np.load(labels/'task_targets.npz') as lab,h5py.File(storage/'datasets/toolhang.h5','r') as h:
        for partition in ('train','validation'):
            rows=lab[f'{partition}_full_rows'];positions=lab[f'{partition}_full_geometry']
            expected=np.concatenate([np.arange(inventory[key]['offset'],inventory[key]['offset']+inventory[key]['length']) for key in split['partitions'][partition]])
            assert np.array_equal(rows,expected) and len(set(rows.tolist()))==len(rows)
            at=0
            for key in split['partitions'][partition]:
                r=inventory[key];offset,length=r['offset'],r['length']
                append(key,partition,np.asarray(pixels[offset:offset+length]),np.asarray(h['action'][offset:offset+length-1]),positions[at:at+length]);at+=length
    from robosuite.environments.base import MujocoEnv
    from lewam.envs.robomimic_gc_env import RoboMimicGCEnv
    MujocoEnv.__init__=seeded_base_initializer(MujocoEnv.__init__,lambda:0,73000)
    random.seed(73000);np.random.seed(73000)
    env=RoboMimicGCEnv(str(ROOT/'assets/robomimic_toolhang_env_meta.json'));env.reset();alignment=[]
    feasibility=storage/'results/rich_supervision/modal'/REFERENCE_RUN/'self_recovery_v2/feasibility'
    for record in accepted:
        assert record['episode_id'] in split['partitions']['train']
        path=feasibility/f"{record['label']}.npz";assert file_sha256(path)==record['trace_sha256']
        with np.load(path) as trace:
            assert validate_trace(trace,True);env.set_state(trace['start_state']);task=env.env.env
            states=np.concatenate([trace['states'][4:],trace['post_final_state'][None]])
            frames=np.concatenate([trace['rgb'][4:],trace['post_final_rgb'][None]])
            fixed={0,len(states)//2,len(states)-1};positions=[]
            for index,state in enumerate(states):
                restore_native_contact_state(task,state);positions.append(snapshot(task)[0])
                assert np.array_equal(state,env.env.get_state()['states'])
                if index in fixed:
                    rendered=np.ascontiguousarray(env.render());error=float(np.abs(rendered.astype(float)-frames[index]).mean())
                    alignment.append(dict(label=record['label'],frame=index,rgb_mean_absolute_error=error))
                    preview=out/'alignment'/f"{record['label']}_{index}.png";preview.parent.mkdir(exist_ok=True)
                    Image.fromarray(np.concatenate([frames[index],rendered],axis=1)).save(preview)
            append(record['label'],'recovery',frames.transpose(0,3,1,2),trace['actions'][4:],np.asarray(positions))
    env.close();atomic_json(out/'alignment.json',alignment)
    assert len(alignment)==21 and max(r['rgb_mean_absolute_error'] for r in alignment)<=1.,'Recovery RGB/geometry alignment gate failed'
    all_images=np.concatenate(images);del images
    prefix=None;original=np.empty((cursor,192),np.float32)
    with torch.no_grad():
        for start in range(0,cursor,128):
            batch=torch.from_numpy(all_images[start:start+128].copy()).cuda().float()/255
            batch=(batch-_IMG_MEAN.cuda())/_IMG_STD.cuda();middle=policy.encoder.trunk[:7](policy.encoder.crop(batch))
            if prefix is None:prefix=np.lib.format.open_memmap(out/'frozen_trunk.npy',mode='w+',dtype=np.float32,shape=(cursor,*middle.shape[1:]))
            prefix[start:start+len(batch)]=middle.cpu().numpy();original[start:start+len(batch)]=tail_encode(policy.encoder,middle).cpu().numpy()
            if start%8192==0:print(json.dumps(dict(stage='cache',frames=start,total=cursor)),flush=True)
    prefix.flush();np.save(out/'teacher_features.npy',original)
    np.savez(out/'targets.npz',actions=np.concatenate(actions).astype(np.float32),geometry=np.concatenate(geometry).astype(np.float32))
    atomic_json(out/'episodes.json',episodes)
    windows=action_windows([e for e in episodes if e['partition']!='validation'])
    val_windows=action_windows([e for e in episodes if e['partition']=='validation'])
    assert len(windows['current'])==58623 and sum(e['frame_count']-1 for e in episodes if e['partition']=='train')==56729
    np.savez(out/'windows.npz',**{k:v for k,v in windows.items() if k!='identities'})
    np.savez(out/'validation_windows.npz',**{k:v for k,v in val_windows.items() if k!='identities'})
    atomic_json(out/'row_identities.json',windows['identities'])


def preparation(storage,out):
    import shutil
    import torch
    from lewam.eval.loaders import load_lewam
    from lewam.rich_supervision.reproducibility import rng_scope,atomic_torch_save,state_hash
    from lewam.rich_supervision.splits import validate_split
    from scripts.train_lewam import _IMG_MEAN,_IMG_STD
    tick=time.monotonic()
    # Explicit engineering continuation: the earlier run stopped before any fit.
    # Reuse its complete immutable cache, never rerun or erase its failed check.
    parent_run='recovery-location-fullpass-20261021-v1'
    parent=storage/'results/rich_supervision/modal'/parent_run/'recovery_location'
    failed=json.loads((parent/'controller_summary.json').read_text())
    assert failed['status']=='failed' and [r['stage'] for r in failed['calls']]==['prepare']
    assert json.loads((parent/'protected_prepare.json').read_text())['status']=='passed'
    assert json.loads((parent/'tests_command.json').read_text())['status']=='passed'
    failure=json.loads((parent/'prepare_command.json').read_text())
    assert failure['status']=='failed' and 'Tensor-likes are not close' in failure['output_tail']
    out.mkdir(parents=True,exist_ok=False);copied={}
    for name in ['frozen_trunk.npy','teacher_features.npy','targets.npz','episodes.json','windows.npz','validation_windows.npz','row_identities.json','alignment.json']:
        origin=parent/'prepared'/name;destination=out/name
        digest=file_sha256(origin);shutil.copyfile(origin,destination);assert file_sha256(destination)==digest;copied[name]=digest
    shutil.copytree(parent/'prepared/alignment',out/'alignment')
    parent_cost=sum(json.loads(p.read_text())['resource_proxy_usd_not_invoice'] for p in parent.glob('compute_*.json'))
    atomic_json(out/'preparation_continuation.json',dict(status='passed',parent_run=parent_run,parent_controller_sha256=file_sha256(parent/'controller_summary.json'),
        source_cache_hashes=copied,parent_resource_proxy_usd_not_invoice=parent_cost,
        reason='Four-image native check versus 128-image cached-prefix batches changed floating-point rounding. Check identical 128-image batches; tolerances unchanged. No fits or scored rollouts ran.'))
    source=storage/'checkpoints'/SOURCE_POLICY;assert file_sha256(source/'lewam_best.pt')==SOURCE_SHA256
    policy,config=load_lewam(SOURCE_POLICY);policy=policy.cuda().eval().requires_grad_(False)
    prefix=np.load(out/'frozen_trunk.npy',mmap_mode='r');original=np.load(out/'teacher_features.npy')
    cursor=len(prefix);assert cursor==73240 and prefix.dtype==np.float32 and original.shape==(cursor,192)
    windows=dict(np.load(out/'windows.npz'));val_windows=dict(np.load(out/'validation_windows.npz'))
    geometry=[np.load(out/'targets.npz')['geometry']];episodes=json.loads((out/'episodes.json').read_text())
    alignment=json.loads((out/'alignment.json').read_text());assert len(alignment)==21 and max(r['rgb_mean_absolute_error'] for r in alignment)<=1
    split=json.loads((storage/'q/q-prepare-20261019-v4/split.json').read_text());validate_split(split)
    assert file_sha256(storage/'datasets/toolhang.h5')==split['dataset_sha256']
    fingerprint=json.loads((storage/'decomp/toolhang/source_fingerprint.json').read_text())
    assert file_sha256(storage/'decomp/toolhang/pixels.npy')==fingerprint['decoded_sha256']
    labels=storage/'results/rich_supervision/modal/coverage-duration-20261020-v1/coverage_duration/labels'
    label_manifest=json.loads((labels/'manifest.json').read_text());assert file_sha256(labels/'task_targets.npz')==label_manifest['label_sha256']
    manifest=json.loads((ROOT/'experiments/rich_supervision/SELF_RECOVERY_FIT.json').read_text())
    inventory={e['episode_id']:e for e in split['episodes']};first=inventory[split['partitions']['train'][0]]
    assert first['length']>=128
    pixels=np.load(storage/'decomp/toolhang/pixels.npy',mmap_mode='r');all_images=np.array(pixels[first['offset']:first['offset']+128],copy=True)
    # Native encoder and prefix-cache equivalence: outputs, trainable gradients, one optimizer update.
    for name,param in policy.named_parameters():param.requires_grad_(trainable(name))
    policy.eval();sample=torch.from_numpy(all_images[:128].copy()).cuda().float()/255
    sample=(sample-_IMG_MEAN.cuda())/_IMG_STD.cuda();params=[p for n,p in policy.encoder.named_parameters() if p.requires_grad]
    optimizer=torch.optim.SGD(params,lr=1e-6);errors=[]
    for iteration in range(2):
        full=policy.encode(sample);cached=tail_encode(policy.encoder,torch.from_numpy(np.array(prefix[:128])).cuda())
        torch.testing.assert_close(full,cached,rtol=1e-5,atol=1e-6)
        g1=torch.autograd.grad(full.square().mean(),params);g2=torch.autograd.grad(cached.square().mean(),params)
        for a,b in zip(g1,g2):torch.testing.assert_close(a,b,rtol=2e-4,atol=2e-6)
        errors.append(dict(iteration=iteration,output_max_error=float((full-cached).abs().max()),gradient_max_error=max(float((a-b).abs().max()) for a,b in zip(g1,g2))))
        optimizer.zero_grad();tail_encode(policy.encoder,torch.from_numpy(np.array(prefix[:128])).cuda()).square().mean().backward();optimizer.step()
    policy.load_state_dict(torch.load(source/'lewam_best.pt',map_location='cuda',weights_only=True));policy.eval()
    z=torch.from_numpy(original[:4]).cuda()[:,None].repeat(1,2,1);pad=torch.zeros(4,2,dtype=torch.bool,device='cuda')
    act=torch.zeros(4,10,7,device='cuda');valid=torch.ones(4,10,device='cuda')
    target=torch.zeros(4,1,192,device='cuda');state_valid=torch.ones(4,1,device='cuda')
    with torch.no_grad(),rng_scope(773,'cuda'):before=policy.loss(z,pad,act,valid,target,state_valid)[0]
    with torch.no_grad(),rng_scope(773,'cuda'):after=policy.loss(z,pad,act,valid,target+100,state_valid*0)[0]
    assert torch.equal(before,after)
    atomic_json(out/'native_parity.json',dict(status='passed',tail_output_and_gradient_checks=errors,future_state_target_action_loss_exact=True))
    del optimizer,policy,sample,all_images;torch.cuda.empty_cache()
    with rng_scope(7,'cuda'):head=make_head().cuda()
    head_optimizer=torch.optim.AdamW(head.parameters(),lr=1e-3,weight_decay=1e-4)
    positions=np.concatenate(geometry).astype(np.float32);current=windows['current'];features=torch.from_numpy(original).cuda();targets=torch.from_numpy(positions).cuda()
    warm=[]
    for epoch in range(5):
        order=pass_order(len(current),epoch);sums=0.
        for start in range(0,len(order),64):
            ix=torch.as_tensor(current[order[start:start+64]],device='cuda');head_optimizer.zero_grad(set_to_none=True)
            loss=torch.nn.functional.smooth_l1_loss(head(features[ix]),targets[ix]);loss.backward();head_optimizer.step();sums+=float(loss)*len(ix)
        warm.append(dict(pass_number=epoch+1,examples=len(order),loss=sums/len(order)));print(json.dumps(dict(stage='warm_head',**warm[-1])),flush=True)
    atomic_torch_save(head.state_dict(),out/'warm_head.pt');atomic_json(out/'warm_head_history.json',warm)
    files=['frozen_trunk.npy','teacher_features.npy','targets.npz','episodes.json','windows.npz','validation_windows.npz','row_identities.json','warm_head.pt']
    atomic_json(out/'summary.json',dict(status='passed',run_id=RUN_ID,seconds=time.monotonic()-tick,files={n:file_sha256(out/n) for n in files},
        train_action_rows=len(current),ordinary_action_rows=56729,recovery_action_rows=1894,ordinary_episodes=120,recovery_episodes=7,
        validation_action_rows=len(val_windows['current']),source_checkpoint_sha256=SOURCE_SHA256,source_config_sha256=file_sha256(source/'lewam_config.json'),
        split_sha256=split['sha256'],ordinary_labels_sha256=label_manifest['label_sha256'],decoded_pixels_sha256=fingerprint['decoded_sha256'],
        recovery_trace_hashes=manifest['accepted_traces'],maximum_recovery_rgb_mae=max(r['rgb_mean_absolute_error'] for r in alignment),
        warm_head_state_sha256=state_hash(head.state_dict()),test_labels_generated=False,source_sha256=file_sha256(Path(__file__))))


def fitting(storage,prepared,out,arm,*,run_id=RUN_ID,fit_seed=7,anchor_weight=1.,expected_preparation_run_id=None,policy_name=None):
    import torch
    import torch.nn.functional as F
    from lewam.eval.loaders import load_lewam
    from lewam.rich_supervision.reproducibility import rng_scope,atomic_torch_save,state_hash,rng_state
    from lewam.rich_supervision.transforms import stable_seed
    from lewam.rich_supervision.staged import add_auxiliary_gradients
    tick=time.monotonic();out.mkdir(parents=True,exist_ok=False)
    prep=json.loads((prepared/'summary.json').read_text());assert prep['status']=='passed' and prep['run_id']==(expected_preparation_run_id or run_id)
    for name,digest in prep['files'].items():assert file_sha256(prepared/name)==digest
    # Frozen prefix is kept on CPU; only selected minibatches occupy GPU memory.
    prefix=np.load(prepared/'frozen_trunk.npy',mmap_mode='r');teacher_features=torch.from_numpy(np.load(prepared/'teacher_features.npy')).cuda()
    target=np.load(prepared/'targets.npz');actions=torch.from_numpy(target['actions']).cuda();geometry=torch.from_numpy(target['geometry']).cuda()
    windows=dict(np.load(prepared/'windows.npz'));val_windows=dict(np.load(prepared/'validation_windows.npz'))
    episodes=json.loads((prepared/'episodes.json').read_text());identities=json.loads((prepared/'row_identities.json').read_text())
    teacher,config=load_lewam(SOURCE_POLICY);teacher=teacher.cuda().eval().requires_grad_(False)
    model,_=load_lewam(SOURCE_POLICY);model=model.cuda();initial={n:p.detach().cpu().clone() for n,p in model.state_dict().items()}
    for n,p in model.named_parameters():p.requires_grad_(trainable(n))
    parameters=[p for p in model.parameters() if p.requires_grad];names=[n for n,p in model.named_parameters() if p.requires_grad]
    optimizer=torch.optim.AdamW([dict(params=[p for n,p in model.named_parameters() if p.requires_grad and not n.startswith('encoder.')],lr=1e-5),
        dict(params=[p for n,p in model.named_parameters() if p.requires_grad and n.startswith('encoder.')],lr=1e-6)],weight_decay=1e-4)
    with rng_scope(7,'cuda'):head=make_head().cuda()
    head.load_state_dict(torch.load(prepared/'warm_head.pt',weights_only=True,map_location='cuda'))
    head_initial_hash=state_hash(head.state_dict());head_optimizer=torch.optim.AdamW(head.parameters(),lr=1e-3,weight_decay=1e-4)
    assert head_initial_hash==prep['warm_head_state_sha256']
    def batch_at(mapping,indices):
        h=mapping['history'][indices];batch_middle=torch.from_numpy(np.array(prefix[h.reshape(-1)],copy=True)).cuda()
        features=tail_encode(model.encoder,batch_middle).reshape(len(indices),2,192)
        hidx=torch.as_tensor(h,device='cuda');pad=torch.as_tensor(mapping['history_pad'][indices],device='cuda')
        aidx=torch.as_tensor(mapping['action_rows'][indices],device='cuda');valid=torch.as_tensor(mapping['action_valid'][indices],device='cuda').float()
        action=actions[aidx].clone();action[~valid.bool()]=0
        label=geometry[torch.as_tensor(mapping['current'][indices],device='cuda')]
        return features,teacher_features[hidx],pad,action,valid,label
    validation_indices=np.random.default_rng(71007).choice(len(val_windows['current']),512,replace=False)
    train_indices=np.random.default_rng(71008).choice(len(windows['current']),512,replace=False)
    atomic_json(out/'diagnostic_rows.json',dict(validation=validation_indices.tolist(),train=train_indices.tolist()))
    def validate(mapping,indices):
        model.eval();head.eval();losses=[];preservation=[];predictions=[];truth=[];drift=[]
        with torch.no_grad():
            for offset in range(0,len(indices),64):
                z,tz,pad,act,valid,label=batch_at(mapping,indices[offset:offset+64]);count=len(z)
                future=z.new_zeros((count,1,192));fv=z.new_zeros((count,1))
                with rng_scope(stable_seed(7,offset,'location-diagnostic-flow'),'cuda'):base,_=model.loss(z,pad,act,valid,future,fv)
                with rng_scope(stable_seed(7,offset,'location-diagnostic-anchor'),'cuda'):anchor=location_anchor(model,teacher,z,tz,pad,act,valid)
                losses.append(float(base));preservation.append(float(anchor));predictions.append(head(z[:,-1]));truth.append(label)
                if offset==0:
                    generator=torch.Generator(device='cuda').manual_seed(771007);noise=model.sample_action_noise(16,'cuda',generator)
                    drift.append(float((model.predict_actions(z[:16],pad[:16],action_noise=noise)-teacher.predict_actions(tz[:16],pad[:16],action_noise=noise)).square().mean().sqrt()))
        return dict(action_loss=float(np.mean(losses)),anchor_loss=float(np.mean(preservation)),decoded_action_normalized_rms=drift[0],
            **location_metrics(torch.cat(predictions),torch.cat(truth)))
    history=[dict(pass_number=0,updates=0,train=validate(windows,train_indices),validation=validate(val_windows,validation_indices))]
    atomic_json(out/'history.json',history);exposures=np.zeros(len(windows['current']),np.int16);gradients=[];orders=[];step=0
    initial_buffers={n:b.detach().cpu().clone() for n,b in model.named_buffers()};nonzero_aux=0;pass_checkpoints=[]
    for epoch in range(PASSES):
        order=pass_order(len(exposures),epoch,seed=fit_seed);orders.append(hashlib.sha256(order.astype('<i8').tobytes()).hexdigest());loss_sum=0.
        for start in range(0,len(order),BATCH_SIZE):
            selected=order[start:start+BATCH_SIZE];model.train();model.encoder.eval();head.train();optimizer.zero_grad(set_to_none=True);head_optimizer.zero_grad(set_to_none=True)
            z,tz,pad,act,valid,label=batch_at(windows,selected);count=len(z)
            with rng_scope(stable_seed(fit_seed,step,'fullpass-flow'),'cuda'):base,_=model.loss(z,pad,act,valid,z.new_zeros((count,1,192)),z.new_zeros((count,1)))
            with rng_scope(stable_seed(fit_seed,step,'fullpass-anchor'),'cuda'):anchor=location_anchor(model,teacher,z,tz,pad,act,valid)
            aux=F.smooth_l1_loss(head(z[:,-1] if arm=='combined' else z[:,-1].detach()),label)
            loss=base+anchor_weight*anchor;loss.backward(retain_graph=arm=='combined')
            if arm=='combined':
                caps=add_auxiliary_gradients(aux,model.encoder.named_parameters(),head.parameters(),cap=.1)
                if caps['weight']>0 and caps['encoder']['auxiliary_norm']>0:nonzero_aux+=1
            else:aux.backward();caps=dict(weight=0.,policy_gradient_contribution=0.)
            norm=torch.nn.utils.clip_grad_norm_(parameters,1.,error_if_nonfinite=True)
            head_norm=torch.nn.utils.clip_grad_norm_(head.parameters(),1.,error_if_nonfinite=True)
            optimizer.step();head_optimizer.step();exposures[selected]+=1;step+=1;loss_sum+=float(base.detach())*count
            record=dict(step=step,pass_number=epoch+1,batch_size=count,base=float(base.detach()),anchor=float(anchor.detach()),location=float(aux.detach()),
                gradient_norm=float(norm),head_gradient_norm=float(head_norm),caps=caps)
            assert all(np.isfinite(record[k]) for k in ('base','anchor','location','gradient_norm','head_gradient_norm'))
            gradients.append(record)
            if step%100==0:
                atomic_json(out/'progress.json',dict(arm=arm,updates=step,pass_number=epoch+1,examples_in_pass=start+count,total_presentations=int(exposures.sum()),elapsed_seconds=time.monotonic()-tick))
                print(json.dumps(dict(arm=arm,updates=step,pass_number=epoch+1,base=record['base'],location=record['location'])),flush=True)
        coverage=check_coverage(exposures,epoch+1)
        for n,b in model.named_buffers():assert torch.equal(initial_buffers[n],b.detach().cpu()),f'Normalization buffer changed: {n}'
        metrics=dict(pass_number=epoch+1,updates=step,coverage=coverage,order_sha256=orders[-1],
            complete_pass_training_action_loss=loss_sum/len(order),train=validate(windows,train_indices),validation=validate(val_windows,validation_indices))
        history.append(metrics);atomic_json(out/'history.json',history);atomic_json(out/'gradients.json',gradients)
        atomic_torch_save(dict(model=model.state_dict(),head=head.state_dict(),optimizer=optimizer.state_dict(),head_optimizer=head_optimizer.state_dict(),
            completed_passes=epoch+1,updates=step,exposures=exposures,rng=rng_state(),order_hashes=orders,history=history),out/f'resume_pass{epoch+1}.pt')
        if epoch+1 in (1,5,10):atomic_torch_save(model.state_dict(),out/f'model_pass{epoch+1}.pt')
        pass_checkpoints.append(dict(completed_passes=epoch+1,path=f'resume_pass{epoch+1}.pt',sha256=file_sha256(out/f'resume_pass{epoch+1}.pt'),model_sha256=file_sha256(out/f'model_pass{epoch+1}.pt') if epoch+1 in (1,5,10) else None))
        atomic_json(out/'pass_checkpoints.json',pass_checkpoints)
        print(json.dumps(dict(arm=arm,**metrics)),flush=True)
    assert step==((len(exposures)+BATCH_SIZE-1)//BATCH_SIZE)*PASSES and (arm!='combined' or nonzero_aux==step)
    final={n:p.detach().cpu() for n,p in model.state_dict().items()}
    assert all(torch.equal(v,final[n]) for n,v in initial.items() if not trainable(n))
    assert any(not torch.equal(v,final[n]) for n,v in initial.items() if n.startswith('encoder.trunk.7.'))
    assert any(not torch.equal(v,final[n]) for n,v in initial.items() if not n.startswith('encoder.'))
    policy=policy_name or f'recovery_location_{arm}_{run_id}';checkpoint=storage/'checkpoints'/policy;checkpoint.mkdir(exist_ok=False)
    atomic_torch_save(final,checkpoint/'lewam_best.pt');atomic_torch_save(head.state_dict(),checkpoint/'location_head.pt')
    (checkpoint/'lewam_config.json').write_bytes((storage/'checkpoints'/SOURCE_POLICY/'lewam_config.json').read_bytes())
    atomic_json(checkpoint/'ft_run.json',dict(protocol='FT_from_P',arm=arm,fit_partition='train',split_sha256=prep['split_sha256'],initial_checkpoint_sha256=SOURCE_SHA256,
        normalization_source='unchanged_P_checkpoint',pretraining_evaluation_overlap=True,test_evaluated=False))
    reloaded,_=load_lewam(policy);assert state_hash(reloaded.state_dict())==state_hash(final)
    episode_counts={e['identity']:dict(partition=e['partition'],action_rows=e['frame_count']-1,presentations=(e['frame_count']-1)*PASSES) for e in episodes if e['partition']!='validation'}
    atomic_json(out/'coverage.json',dict(**check_coverage(exposures,PASSES),episodes=episode_counts,order_hashes=orders))
    np.save(out/'exposures.npy',exposures)
    entry=dict(status='passed',run_id=run_id,fit_seed=fit_seed,anchor_weight=anchor_weight,arm=arm,policy=policy,sha256=file_sha256(checkpoint/'lewam_best.pt'),config_sha256=file_sha256(checkpoint/'lewam_config.json'),
        initial_checkpoint_sha256=SOURCE_SHA256,initial_head_state_sha256=head_initial_hash,updates=step,passes=PASSES,nonzero_auxiliary_policy_updates=nonzero_aux,
        coverage=check_coverage(exposures,PASSES),trainable_names=names,order_hashes=orders,seconds=time.monotonic()-tick,
        preparation_summary_sha256=file_sha256(prepared/'summary.json'),source_sha256=file_sha256(Path(__file__)),test_evaluated=False)
    atomic_json(out/'summary.json',entry)


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--stage',choices=['prepare',*ARMS],required=True)
    p.add_argument('--storage',type=Path,required=True);p.add_argument('--output',type=Path,required=True);args=p.parse_args();configure()
    if args.stage=='prepare':preparation(args.storage,args.output)
    else:fitting(args.storage,args.output.parent/'prepared',args.output,args.stage)


if __name__=='__main__':main()
