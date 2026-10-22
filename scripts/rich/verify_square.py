"""Independent CPU readback of both full fits, source joins and the Square-only test lock."""
from pathlib import Path
import argparse
import json
import math
import sys
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
import numpy as np
from lewam.rich_supervision.square import *
from lewam.rich_supervision.provenance import atomic_json,file_sha256,utc_now
from lewam.rich_supervision.splits import validate_split,train_action_statistics


def main():
    import h5py,torch
    torch.set_num_threads(4);torch.set_num_interop_threads(2)
    from lewam.models.lewam import build_model
    from lewam.rich_supervision.reproducibility import rng_scope,state_hash
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--storage',type=Path,required=True);a=p.parse_args()
    root=output_root(a.storage);prepared=prepared_root(a.storage)
    manifest=json.loads((prepared/'manifest.json').read_text());assert manifest['status']=='passed'
    for name,row in manifest['files'].items():assert file_sha256(prepared/name)==row['sha256'],name
    split=json.loads((prepared/'split.json').read_text());validate_split(split)
    assert file_sha256(a.storage/'datasets/square/ph/demo_v15.hdf5')==DATASET_SHA256
    with h5py.File(prepared/'square.h5','r') as h:actions=np.asarray(h['action']);states=np.asarray(h['state'])
    stats=json.loads((prepared/'action_statistics.json').read_text());assert train_action_statistics(actions,split)==stats
    geometry=np.load(prepared/'geometry.npy');pixels=np.load(prepared/'pixels.npy',mmap_mode='r')
    eligible=np.concatenate([np.arange(e['offset'],e['offset']+e['length']-5) for e in sorted(split['episodes'],key=lambda r:r['offset']) if e['episode_id'] in split['partitions']['train']])
    for e in split['episodes']:
        if e['episode_id'] in split['partitions']['test']:
            selection=slice(e['offset'],e['offset']+e['length']);assert np.isnan(geometry[selection]).all() and not pixels[selection].any()
    identities=0;inventory={e['episode_id']:e for e in split['episodes']}
    for line in (prepared/'label_identities.jsonl').open():
        row=json.loads(line);e=inventory[row['episode_id']];assert row['episode_id'] not in split['partitions']['test']
        index=e['offset']+row['step'];assert index==row['row']
        assert array_hash(states[index])==row['state_sha256'] and array_hash(pixels[index].transpose(1,2,0))==row['rgb_sha256']
        assert array_hash(geometry[index])==row['target_sha256'];identities+=1
    assert identities==sum(e['length'] for e in split['episodes'] if e['episode_id'] not in split['partitions']['test'])
    # A second geometry producer reconstructs first/middle/last rows of every TRAIN/validation demo, without a renderer.
    from robomimic.utils.env_utils import create_env_from_metadata
    import robomimic.utils.obs_utils as obs_utils
    from lewam.rich_supervision.square_runtime import SquareRuntime
    obs_utils.initialize_obs_modality_mapping_from_dict({'rgb':[],'low_dim':[]})
    metadata=json.loads((prepared/'env_meta.json').read_text());metadata['env_kwargs']['use_camera_obs']=False
    env=create_env_from_metadata(env_meta=metadata,render=False,render_offscreen=False,use_image_obs=False)
    adapter=object.__new__(SquareRuntime);adapter.env=env;checks=0;max_error=0.
    with h5py.File(a.storage/'datasets/square/ph/demo_v15.hdf5','r') as source:
        for e in split['episodes']:
            if e['episode_id'] in split['partitions']['test']:continue
            group=source['data'][e['episode_id']]
            for step in sorted({0,e['length']//2,e['length']-1}):
                env.reset_to({'model':group.attrs['model_file'],'states':np.asarray(group['states'][step])})
                error=float(np.max(np.abs(adapter.geometry()-geometry[e['offset']+step])))
                assert error<=1e-6;max_error=max(max_error,error);checks+=1
    close=getattr(env.env,'close',None)
    if close:close()
    outcomes={};steps=math.ceil(len(eligible)/64);configs=[]
    for arm in ARMS:
        out=root/'fits'/arm;summary=json.loads((out/'summary.json').read_text());checkpoint=a.storage/'checkpoints'/policy_name(arm)
        assert summary['status']=='passed' and summary['pretrained'] is False and summary['passes']==120
        assert summary['minimum_exposure']==summary['maximum_exposure']==120
        assert summary['examples']==len(eligible) and summary['total_presentations']==120*len(eligible) and summary['updates']==120*steps
        assert summary['split_sha256']==split['sha256'] and summary['preparation_sha256']==file_sha256(prepared/'manifest.json')
        assert summary['training_library_sha256']==file_sha256(ROOT/'lewam/rich_supervision/square_training.py')
        assert summary['checkpoint_sha256']==file_sha256(checkpoint/'lewam_best.pt')
        config=json.loads((checkpoint/'lewam_config.json').read_text());configs.append(config)
        assert config['action_mean']==stats['action_mean'] and config['action_std']==stats['action_std']
        with rng_scope(FIT_SEED):initial=build_model(config)
        assert state_hash(initial.state_dict())==summary['initial_model_sha256']
        final=torch.load(checkpoint/'lewam_best.pt',map_location='cpu',weights_only=True)
        assert set(final)==set(initial.state_dict()) and all(torch.isfinite(value).all() for value in final.values())
        assert state_hash(final)==summary['final_state_sha256']
        initial.load_state_dict(final,strict=True)
        for number in (30,60,90,120):
            snapshot=torch.load(checkpoint/f'pass_{number}.pt',map_location='cpu',weights_only=True);initial.load_state_dict(snapshot,strict=True)
            assert all(torch.isfinite(value).all() for value in snapshot.values())
        assert file_sha256(checkpoint/'pass_120.pt')==summary['checkpoint_sha256'] or state_hash(snapshot)==state_hash(final)
        resume=torch.load(checkpoint/'square_full.pt',map_location='cpu',weights_only=False)
        assert file_sha256(checkpoint/'square_full.pt')==summary['resume_sha256']
        assert resume['pass_number']==120 and resume['updates']==summary['updates'] and np.all(resume['exposures']==120)
        assert state_hash(resume['model'])==summary['final_state_sha256']
        history=json.loads((out/'history.json').read_text());assert [r['pass_number'] for r in history]==list(range(1,121))
        assert all(r['training_rows']==len(eligible) and r['updates']==r['pass_number']*steps for r in history)
        assert len(json.loads((out/'resume_history.json').read_text()))==120
        sequences=[eligible[epoch_order(len(eligible),epoch)] for epoch in range(120)]
        expected_orders=[array_hash(sequence) for sequence in sequences]
        assert summary['order_hashes']==resume['order_hashes']==expected_orders
        assert file_sha256(out/'gradients.jsonl')==summary['gradient_stream_sha256']
        records=0;active=0
        with (out/'gradients.jsonl').open() as stream:
            for row in map(json.loads,stream):
                epoch=row['epoch']-1;step=row['batch'];expected=sequences[epoch][step*64:(step+1)*64]
                assert np.array_equal(row['rows'],expected) and row['applied_aux']==(arm=='location')
                coefficient=row['coefficient'];assert 0<=coefficient<=1
                for group in ('encoder','projector'):
                    assert coefficient*row[f'raw_aux_{group}_norm']<=.100001*row[f'base_{group}_norm']+1e-10
                assert np.isfinite([coefficient,row['preclip_norm'],row['head_preclip_norm']]).all()
                active+=int(row['applied_aux'] and coefficient>0 and row['raw_aux_encoder_norm']>0);records+=1
        assert records==summary['updates'] and (active==records if arm=='location' else active==0)
        outcomes[arm]=dict(checkpoint_sha256=summary['checkpoint_sha256'],initial_model_sha256=summary['initial_model_sha256'],
                           initial_head_sha256=summary['initial_head_sha256'],passes=120,updates=records,examples=len(eligible),
                           exact_target_row_order=True,active_auxiliary_updates=active,policy=summary['policy'])
    assert configs[0]==configs[1]
    assert outcomes['vanilla']['initial_model_sha256']==outcomes['location']['initial_model_sha256']
    assert outcomes['vanilla']['initial_head_sha256']==outcomes['location']['initial_head_sha256']
    result=dict(status='passed',checked_at=utc_now(),arms=outcomes,all_source_frame_target_identities_verified=identities,
                independent_geometry_checks=checks,independent_geometry_max_error=max_error,test_labels_generated=False,
                split_sha256=split['sha256'],source_sha256=file_sha256(Path(__file__)))
    atomic_json(root/'weights_verification.json',result)
    lock=dict(status='locked',locked_at=utc_now(),split_sha256=split['sha256'],protocol_sha256=file_sha256(ROOT/'experiments/rich_supervision/SQUARE_RUN.md'),
              endpoints={arm:outcomes[arm]['checkpoint_sha256'] for arm in ARMS},scope='Square-only unseen-initialization final inference; Tool Hang TEST stays sealed')
    with (root/'square_test_lock.json').open('x') as f:json.dump(lock,f,indent=2)
    print(json.dumps(result),flush=True)


if __name__=='__main__':main()
