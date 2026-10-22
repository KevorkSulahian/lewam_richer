"""Verify the pinned raw Square release; render TRAIN/validation with dense geometry."""
from pathlib import Path
import argparse
import hashlib
import importlib.metadata
import json
import sys
import time
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
import numpy as np
from lewam.rich_supervision.square import *
from lewam.rich_supervision.provenance import atomic_json,file_sha256,utc_now
from lewam.rich_supervision.splits import grouped_split,train_action_statistics


def main():
    import h5py
    from PIL import Image,ImageDraw
    from lewam.rich_supervision.square_runtime import SquareRuntime
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--storage',type=Path,required=True);args=p.parse_args()
    start=time.monotonic();storage=args.storage;out=output_root(storage)/'preparation_v2';out.mkdir(parents=True,exist_ok=False)
    prepared=prepared_root(storage);prepared.mkdir(parents=True,exist_ok=False)
    source=storage/'datasets/square/ph/demo_v15.hdf5';assert file_sha256(source)==DATASET_SHA256
    atomic_json(out/'protocol.json',primary_protocol())
    with h5py.File(source,'r') as h:
        metadata=json.loads(h['data'].attrs['env_args']);assert metadata['env_name']=='NutAssemblySquare'
        keys=sorted(h['data'],key=lambda k:int(k.split('_')[-1]));assert len(keys)==200
        runtime=SquareRuntime(metadata);inventory=[];offset=0;all_actions=[];all_states=[];initial_images=[]
        for index,key in enumerate(keys):
            group=h['data'][key];actions=np.asarray(group['actions']);states=np.asarray(group['states']);xml=group.attrs['model_file']
            assert actions.shape==(len(states),7) and len(actions)>10 and np.isfinite(actions).all() and np.isfinite(states).all()
            assert np.max(np.abs(actions))<=1.000001
            image=runtime.reset(xml,states[0]);initial_images.append(image)
            inventory.append(dict(episode_id=key,ep_idx=index,offset=offset,length=len(actions),
                initial_state_sha256=array_hash(states[0]),initial_rgb_sha256=array_hash(image),
                trajectory_sha256=hashlib.sha256(states.tobytes()+actions.tobytes()).hexdigest(),
                model_xml_sha256=hashlib.sha256(xml.encode()).hexdigest()))
            offset+=len(actions);all_actions.append(actions);all_states.append(states)
        split=grouped_split(inventory,DATASET_SHA256,seed=SPLIT_SEED)
        original=storage/'square'/RUN_ID/'split.json'
        assert split==json.loads(original.read_text()),'Engineering continuation must preserve the original split and RGB fingerprints'
        actions=np.concatenate(all_actions).astype(np.float32);states=np.concatenate(all_states)
        stats=train_action_statistics(actions,split)
        atomic_json(prepared/'split.json',split);atomic_json(prepared/'action_statistics.json',stats)
        atomic_json(prepared/'env_meta.json',metadata)
        atomic_json(out/'split.json',split);atomic_json(out/'action_statistics.json',stats)
        count=len(actions)
        pixels=np.lib.format.open_memmap(prepared/'pixels.npy',mode='w+',dtype=np.uint8,shape=(count,3,224,224));pixels[:]=0
        geometry=np.full((count,12),np.nan,np.float32);bank=np.zeros((count,4,2),np.uint8)
        from lewam.rich_supervision.transforms import frame_crop_bank
        quality=[];previews=[];endpoints=[];replays=[];label_ids=[]
        for episode in inventory:
            key=episode['episode_id'];partition=next(k for k,v in split['partitions'].items() if key in v)
            if partition=='test':continue
            group=h['data'][key];recorded=np.asarray(group['states']);xml=group.attrs['model_file']
            runtime.reset(xml,recorded[0]);base=episode['offset'];length=episode['length']
            for step,state in enumerate(recorded):
                runtime.restore(state);image=runtime.image();target=runtime.geometry();row=base+step
                pixels[row]=image.transpose(2,0,1);geometry[row]=target;bank[row]=frame_crop_bank(DATASET_SHA256,key,step)
                label_ids.append((key,step,row,array_hash(state),array_hash(image),array_hash(target)))
                if step in {0,length//2,length-1} and key in split['partitions'][partition][:6]:
                    before=runtime.state();runtime.restore(before);again=runtime.image();target_again=runtime.geometry()
                    assert np.array_equal(image,again) and np.array_equal(target,target_again)
                    quality.append(dict(episode_id=key,partition=partition,step=step,rgb_exact=True,geometry_exact=True,
                                        image_sha256=array_hash(image),target_sha256=array_hash(target)))
                    if len(previews)<12:previews.append((key,step,image,target))
            endpoints.append(dict(episode_id=key,partition=partition,terminal_native_success=runtime.success()))
            pixels.flush()
            atomic_json(out/'progress.json',dict(phase='rendering_train_validation',episode=key,completed_frames=len(label_ids),updated_at=utc_now()))
        # Recorded expert controls are TRAIN-only and run without mid-trajectory restoration.
        by_id={e['episode_id']:e for e in inventory}
        # Keep the secondary EGL renderer alive for the entire comparison. Closing
        # one renderer mid-continuation can invalidate another live GL context.
        shadow=SquareRuntime(metadata,seed=81001)
        for key in split['partitions']['train'][:12]:
            episode=by_id[key];group=h['data'][key];recorded=np.asarray(group['states']);native_actions=np.asarray(group['actions'])
            runtime.reset(group.attrs['model_file'],recorded[0]);hits=[];live_checks=[]
            for step,action in enumerate(native_actions):
                image,success=runtime.step(action);hits.append(success)
                if step in {0,len(native_actions)//2}:
                    # Restore in a separate simulator; do not disturb the live expert continuation.
                    live=runtime.state()
                    restored=shadow.reset(group.attrs['model_file'],live,seed=81001)
                    error=float(np.abs(image.astype(float)-restored).mean());live_checks.append(error)
                    atomic_json(out/'live_restoration_checks.json',dict(episode_id=key,step=step,rgb_mae=error,threshold=5.))
            assert all(v<5. for v in live_checks),'Live/restored observations diverge materially'
            replays.append(dict(episode_id=key,success=any(hits),steps=len(hits),live_restored_rgb_mae=live_checks))
            atomic_json(out/'expert_replay.json',dict(status='running',records=replays))
        runtime.close();shadow.close()
        successes=sum(r['success'] for r in replays)
        quality_receipt=dict(status='passed' if successes>=10 else 'failed',source_env_version=metadata.get('env_version'),
            runtime={name:importlib.metadata.version(name) for name in ('robosuite','mujoco','robomimic','torch')},
            episodes=200,frames=count,action_min=float(actions.min()),action_max=float(actions.max()),
            duplicate_groups=len(split['groups']),maximum_group_size=max(map(len,split['groups'])),
            rendered_partitions=['train','validation'],rendered_frames=len(label_ids),test_labels_generated=False,
            restoration_checks=quality,expert_replays=replays,expert_successes=successes,required_expert_successes=10,
            terminal_state_successes={part:sum(r['terminal_native_success'] for r in endpoints if r['partition']==part) for part in ('train','validation')},
            label_source='same-render simulator geometry; not human annotations',source_sha256=DATASET_SHA256)
        atomic_json(out/'data_quality.json',quality_receipt)
        if successes<10:raise RuntimeError('Square expert action-replay gate failed; no training authorized from these rendered targets')
        assert len(quality)>=30
        test_rows=np.concatenate([np.arange(e['offset'],e['offset']+e['length']) for e in inventory if e['episode_id'] in split['partitions']['test']])
        assert np.isnan(geometry[test_rows]).all() and not np.any(pixels[test_rows])
        np.save(prepared/'geometry.npy',geometry);np.save(prepared/'crop_bank.npy',bank)
        with (prepared/'label_identities.jsonl').open('w') as f:
            for key,step,row,state_hash,rgb_hash,target_hash in label_ids:
                f.write(json.dumps(dict(episode_id=key,step=step,row=row,state_sha256=state_hash,rgb_sha256=rgb_hash,target_sha256=target_hash))+'\n')
        with h5py.File(prepared/'square.h5','w') as flat:
            flat.create_dataset('action',data=actions);flat.create_dataset('state',data=states)
            flat.create_dataset('ep_offset',data=np.asarray([e['offset'] for e in inventory],np.int64))
            flat.create_dataset('ep_len',data=np.asarray([e['length'] for e in inventory],np.int64))
        sheet=Image.new('RGB',(224*4,250*3),'white');draw=ImageDraw.Draw(sheet)
        for i,(key,step,image,target) in enumerate(previews):
            x=(i%4)*224;y=(i//4)*250;sheet.paste(Image.fromarray(image),(x,y+26));draw.text((x+3,y+3),f'{key} frame{step}',fill='black')
        sheet.save(out/'source_contact_sheet.png')
        files={p.name:dict(sha256=file_sha256(p),bytes=p.stat().st_size) for p in prepared.iterdir() if p.is_file()}
        manifest=dict(status='passed',run_id=RUN_ID,prepared=str(prepared),source_sha256=DATASET_SHA256,
            split_sha256=split['sha256'],action_statistics_sha256=stats['sha256'],files=files,
            train_eligible_rows=sum(e['length']-5 for e in inventory if e['episode_id'] in split['partitions']['train']),
            validation_eligible_rows=sum(e['length']-5 for e in inventory if e['episode_id'] in split['partitions']['validation']),
            geometry_dimensions=12,target_names=TARGET_NAMES,test_images_or_geometry_used_for_training=False,
            data_quality_sha256=file_sha256(out/'data_quality.json'),seconds=time.monotonic()-start,
            source_sha256s={str(p.relative_to(ROOT)):file_sha256(p) for p in [Path(__file__),ROOT/'lewam/rich_supervision/square.py',ROOT/'lewam/rich_supervision/square_runtime.py']})
        atomic_json(prepared/'manifest.json',manifest);atomic_json(out/'summary.json',manifest)
        print(json.dumps(dict(status='passed',frames=count,train_eligible_rows=manifest['train_eligible_rows'],expert_successes=successes)),flush=True)


if __name__=='__main__':main()
