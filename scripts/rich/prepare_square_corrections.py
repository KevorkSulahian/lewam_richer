"""Independent CPU curation and native alignment checks; TRAIN successes only."""
from pathlib import Path
import argparse,json,sys
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
import numpy as np
from lewam.rich_supervision.square_corrections import *
from lewam.rich_supervision.square import prepared_root,DATASET_SHA256
from lewam.rich_supervision.provenance import atomic_json,file_sha256

def main():
    import h5py
    from lewam.rich_supervision.square_runtime import SquareRuntime
    from lewam.rich_supervision.transforms import frame_crop_bank
    from scripts.rich.qualify_square_corrections import restore_reference
    p=argparse.ArgumentParser();p.add_argument('--storage',type=Path,required=True);a=p.parse_args()
    root=output_root(a.storage);collection=root/'collection';out=root/'prepared';out.mkdir(parents=True,exist_ok=True)
    split=json.loads((prepared_root(a.storage)/'split.json').read_text());records=json.loads((collection/'records.json').read_text())
    controls=json.loads((collection/'controls.json').read_text());selected,gate=select_corrections(records,controls,split['partitions']['train'])
    atomic_json(out/'selection_gate.json',gate)
    if not gate['passed']:raise ValueError('Insufficient reliable independent TRAIN corrections; do not fit')
    source=a.storage/'datasets/square/ph/demo_v15.hdf5';assert file_sha256(source)==DATASET_SHA256
    allpixels=[];allactions=[];banks=[];starts=[];lengths=[];offsets=[];inventory=[];offset=0;rgb_errors=[]
    with h5py.File(source,'r') as h:
        runtime=SquareRuntime(json.loads(h['data'].attrs['env_args']))
        try:
            for r in selected:
                path=Path(r['path']);assert file_sha256(path)==r['trace_sha256']
                telemetry=json.loads(path.with_suffix('.json').read_text());episode=r['episode_id'];takeover=r['takeover_step']
                with np.load(path) as t:
                    pixels=t['pixels'];actions=t['actions'];states=t['states'];post=t['post_states'];flags=t['success']
                    n=len(actions);assert pixels.shape==(n+1,224,224,3) and states.shape==post.shape==(n,45)
                    assert np.isfinite(actions).all() and np.max(np.abs(actions))<=1.000001
                    assert np.array_equal(states[1:],post[:-1]) and np.allclose(post[:,0]-states[:,0],.05,atol=1e-7)
                    assert not np.any(flags[:takeover]) and max(ti['height'] for ti in telemetry[:takeover])<.04
                    group=h['data'][episode];runtime.reset(group.attrs['model_file'],group['states'][0]);task=runtime.env.env
                    for i in range(n):
                        restore_reference(task,post[i]);s=scene(task)
                        assert s['success']==bool(flags[i]) and s['grasp']==telemetry[i]['native_grasp']
                    assert all(flags[-3:]) and not s['grasp'] and np.linalg.norm(s['eef'][:3,3]-s['nut'][:3,3])>.08
                    assert telemetry[-1]['open_ticks']>=12
                    for i in sorted({takeover,min(n-1,takeover+10),n-1}):
                        restore_reference(task,states[i]);rendered=runtime.image()
                        rgb_errors.append(float(np.abs(rendered.astype(float)-pixels[i].astype(float)).mean()))
                    rows=corrective_starts([t['height'] for t in telemetry],takeover,n);assert len(rows)>0
                    assert rows.min()>=takeover and rows.max()+5<=n
                    offsets.append(offset);lengths.append(n+1);starts.extend((offset+rows).tolist())
                    allpixels.append(pixels.transpose(0,3,1,2));allactions.append(np.concatenate([actions,np.zeros((1,7),np.float32)]))
                    banks.append(np.asarray([frame_crop_bank(r['trace_sha256'],episode,i) for i in range(n+1)],np.uint8))
                    inventory.append(dict(**r,offset=offset,frames=n+1,eligible_starts=rows.tolist()));offset+=n+1
        finally:runtime.close()
    assert len(starts)>=512,'Insufficient distinct corrective windows'
    assert np.median(rgb_errors)<5 and max(rgb_errors)<8,'Pre-action RGB/state alignment failed'
    np.save(out/'pixels.npy',np.concatenate(allpixels));np.save(out/'crop_bank.npy',np.concatenate(banks));np.save(out/'eligible_starts.npy',np.asarray(starts,np.int64))
    with h5py.File(out/'corrections.h5','w') as h:
        h.create_dataset('action',data=np.concatenate(allactions));h.create_dataset('ep_offset',data=offsets);h.create_dataset('ep_len',data=lengths)
    # Original successful pickup windows, matched extra-batch size but ordinary source.
    base={e['episode_id']:e for e in split['episodes']};ordinary=[]
    for c in controls:
        if not c['qualified_success']:continue
        key=c['episode_id'];refpath=collection/f'{key}_reference.npz'
        if not refpath.exists():
            # First16 references are retained beside their qualification controls.
            refpath=Path(c['path']).parent/f'{key}_reference.npz'
        with np.load(refpath) as ref:
            begin=max(0,int(ref['close_index'])-10);end=min(base[key]['length']-6,int(ref['lift_index'])+10)
        ordinary.extend(range(base[key]['offset']+begin,base[key]['offset']+end+1))
    assert len(ordinary)>=512;np.save(out/'control_starts.npy',np.asarray(sorted(set(ordinary)),np.int64))
    atomic_json(out/'inventory.json',inventory)
    files={p.name:dict(sha256=file_sha256(p),bytes=p.stat().st_size) for p in out.iterdir() if p.is_file() and p.name!='manifest.json'}
    atomic_json(out/'manifest.json',dict(status='passed',selected_traces=len(selected),distinct_demos=gate['distinct_demos'],eligible_starts=len(starts),
        control_starts=len(set(ordinary)),source_weights_sha256=SOURCE_SHA,source_config_sha256=CONFIG_SHA,split_sha256=split['sha256'],
        source_statistics_sha256=file_sha256(prepared_root(a.storage)/'action_statistics.json'),rgb_alignment_mae=rgb_errors,
        original_statistics_preserved=True,learner_actions_used_as_targets=False,test_access=False,files=files))
if __name__=='__main__':main()
