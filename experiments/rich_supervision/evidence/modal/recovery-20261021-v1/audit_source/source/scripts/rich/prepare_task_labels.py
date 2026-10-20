"""Build train/validation relative-pose and contact-proxy targets; never label test."""
from pathlib import Path
import argparse
import hashlib
import inspect
import json
import sys
import time
import numpy as np
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
from lewam.rich_supervision.provenance import atomic_json,file_sha256
from lewam.rich_supervision.task_supervision import snapshot,REGRESSION_NAMES,BINARY_NAMES
from lewam.rich_supervision.staged import WARM_RUN
from lewam.rich_supervision.splits import content_hash
from lewam.rich_supervision.replay import array_sha256


def main():
    import h5py,hdf5plugin,torch
    from lewam.envs.robomimic_gc_env import RoboMimicGCEnv
    from lewam.rich_supervision.splits import validate_split
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--storage',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True);args=p.parse_args();args.output.mkdir(parents=True,exist_ok=False)
    q=args.storage/'q/q-prepare-20261019-v4';split=json.loads((q/'split.json').read_text());validate_split(split)
    if file_sha256(args.storage/'datasets/toolhang.h5')!=split['dataset_sha256']:raise ValueError('Dataset bytes differ')
    decoded=json.loads((args.storage/'decomp/toolhang/source_fingerprint.json').read_text())
    if file_sha256(args.storage/'decomp/toolhang/pixels.npy')!=decoded['decoded_sha256']:raise ValueError('Decoded pixels differ')
    alignment=json.loads((args.storage/'results/rich_supervision/modal/q-prepare-20261019-v4/q_prepare/oracle_alignment.json').read_text())
    if alignment['status']!='passed':raise ValueError('Existing state-to-image alignment gate missing')
    source=args.storage/'results/rich_supervision/modal'/WARM_RUN/'grounding_diagnostics'
    old=json.loads((source/'persistent_artifacts.json').read_text());cache_path=source/'frozen_features.pt'
    if file_sha256(cache_path)!=old['frozen_features.pt']['sha256']:raise ValueError('Dense identity cache differs')
    cache=torch.load(cache_path,map_location='cpu',weights_only=False)
    pixels=np.load(args.storage/'decomp/toolhang/pixels.npy',mmap_mode='r')
    inventory={r['episode_id']:r for r in split['episodes']}
    env=RoboMimicGCEnv(str(ROOT/'assets/robomimic_toolhang_env_meta.json'))
    arrays={};records={};start=time.monotonic()
    with h5py.File(args.storage/'datasets/toolhang.h5','r') as h:
        env.set_state(h['state'][cache['train']['records'][0]['row']]);task=env.env.env
        for partition in ['train','validation']:
            records[partition]=cache[partition]['records'];reg=[];binary=[]
            for index,record in enumerate(records[partition]):
                episode=inventory[record['episode_id']];row=record['row']
                if record['episode_id'] not in split['partitions'][partition]:raise ValueError('Partition identity differs')
                if not episode['offset']<=row<row+2<episode['offset']+episode['length']:raise ValueError('Future state crosses episode')
                if hashlib.sha256(np.ascontiguousarray(pixels[row].transpose(1,2,0)).tobytes()).hexdigest()!=record['image_sha256']:
                    raise ValueError('Image identity differs')
                task.sim.set_state_from_flattened(np.asarray(h['state'][row]));task.sim.forward()
                geometry,flags=snapshot(task);persistent=bool(flags[2] and flags[3])
                for future in [row+1,row+2]:
                    task.sim.set_state_from_flattened(np.asarray(h['state'][future]));task.sim.forward()
                    persistent=persistent and bool(task._check_success())
                reg.append(geometry);binary.append([*flags,float(persistent)])
                if (index+1)%200==0:print(json.dumps({'partition':partition,'rows':index+1}),flush=True)
            arrays[partition+'_geometry']=np.asarray(reg,np.float32)
            arrays[partition+'_binary']=np.asarray(binary,np.float32)
            arrays[partition+'_rows']=np.asarray([r['row'] for r in records[partition]],np.int64)
    labels=args.output/'task_targets.npz';np.savez_compressed(labels,**arrays)
    counts={p:arrays[p+'_binary'].sum(axis=0).tolist() for p in records}
    train_count=len(records['train']);positive=np.asarray(counts['train'])
    if np.any(positive<10) or np.any(train_count-positive<10):raise ValueError('Insufficient positive/negative training support')
    manifest={'status':'passed','split_sha256':split['sha256'],'source_dataset_sha256':split['dataset_sha256'],
        'cache_sha256':file_sha256(cache_path),'label_sha256':file_sha256(labels),
        'record_identity_sha256':{p:content_hash(records[p]) for p in records},
        'record_counts':{p:len(records[p]) for p in records},
        'row_array_sha256':{p:array_sha256(arrays[p+'_rows']) for p in records},
        'regression_names':REGRESSION_NAMES,'binary_names':BINARY_NAMES,
        'positive_counts':counts,'pos_weight_train_only':np.clip((train_count-positive)/positive,.5,20).tolist(),
        'test_labels_generated':False,'translation_scale_m':.1,'persistent_frames':3,
        'contact_semantics':'Recomputed bilateral-contact/hanging proxies; not human labels or live-step ground truth.',
        'state_image_alignment_gate':'Reused passed Q simulator alignment; known robosuite 1.4.1 dataset / pinned 1.5.1 reconstruction.',
        'elapsed_seconds':time.monotonic()-start,'producer_sha256':file_sha256(Path(__file__))}
    manifest['task_definition_sha256']=file_sha256(Path(inspect.getsourcefile(type(task))))
    manifest['alignment_receipt_sha256']=file_sha256(args.storage/'results/rich_supervision/modal/q-prepare-20261019-v4/q_prepare/oracle_alignment.json')
    atomic_json(args.output/'manifest.json',manifest);print(json.dumps({'status':'passed','positive_counts':counts},indent=2))


if __name__=='__main__':main()
