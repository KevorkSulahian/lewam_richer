"""Independently audit paired traces, prepare compressed TRAIN data and blinded review."""
from pathlib import Path
import argparse
import json
import shutil
import subprocess
import sys
import time
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
import numpy as np
from lewam.rich_supervision.rss_study import output_root, paired_source_gate
from lewam.rich_supervision.rss_review import make_assignments
from lewam.rich_supervision.provenance import atomic_json, file_sha256, utc_now
from lewam.rich_supervision.square import prepared_root, DATASET_SHA256, array_hash
from lewam.rich_supervision.square_corrections import scene
from scripts.rich.qualify_square_corrections import restore_reference


def main():
    import h5py
    from lewam.rich_supervision.square_runtime import SquareRuntime
    from lewam.rich_supervision.transforms import frame_crop_bank
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--storage',type=Path,required=True)
    a=p.parse_args();root=output_root(a.storage);collection=root/'collection-v1';out=root/'preparation-v1'
    out.mkdir(parents=True,exist_ok=True);tick=time.monotonic()
    assert not (out/'invocation.json').exists(),'Do not repeat completed/ambiguous preparation'
    records=json.loads((collection/'records.json').read_text());assert len(records)==240
    split=json.loads((prepared_root(a.storage)/'split.json').read_text());allowed=set(split['partitions']['train'])
    assert all(r['episode_id'] in allowed and r['partition']=='train' for r in records)
    gate=paired_source_gate(records);selected=set(gate['selected'])
    atomic_json(out/'invocation.json',dict(created_at=utc_now(),collection_records_sha256=file_sha256(collection/'records.json'),
        script_sha256=file_sha256(__file__),source_gate=gate,test_access=False,training_submitted=False))
    source=a.storage/'datasets/square/ph/demo_v15.hdf5';assert file_sha256(source)==DATASET_SHA256
    review_pairs=[];trace_checks=[];rgb_errors=[];total_flags=0;prepared={};handles={}
    if gate['passed']:
        for arm in ('reset','progress'):
            path=out/(arm+'.h5');h=h5py.File(path,'x');handles[arm]=h
            h.create_dataset('pixels',shape=(0,224,224,3),maxshape=(None,224,224,3),dtype='u1',chunks=(1,224,224,3),compression='gzip',compression_opts=1)
            h.create_dataset('action',shape=(0,7),maxshape=(None,7),dtype='f4')
            prepared[arm]=dict(offsets=[],lengths=[],starts=[],banks=[],inventory=[],offset=0)
    with h5py.File(source,'r') as raw:
        runtime=SquareRuntime(json.loads(raw['data'].attrs['env_args']))
        try:
            for ordinal,row in enumerate(records):
                if not row['pair']:continue
                take=row['takeover_step'];episode=row['episode_id'];prefix=None
                runtime.reset(raw['data'][episode].attrs['model_file'],raw['data'][episode]['states'][0]);task=runtime.env.env
                for item in row['pair']:
                    path=Path(item['path']);assert file_sha256(path)==item['trace_sha256']
                    assert file_sha256(path.with_suffix('.mp4'))==item['video_sha256']
                    meta=json.loads(path.with_suffix('.json').read_text())
                    with np.load(path) as t:
                        actions=t['actions'];states=t['states'];post=t['post_states'];pixels=t['pixels'];flags=t['success'];n=len(actions)
                        assert actions.shape==(n,7) and states.shape==post.shape==(n,45)
                        assert pixels.shape==(n+1,224,224,3) and pixels.dtype==np.uint8 and flags.shape==(n,)
                        assert len(meta)==n and np.isfinite(actions).all() and np.max(np.abs(actions))<=1.000001
                        assert np.array_equal(states[1:],post[:-1])
                        assert np.allclose(post[:,0]-states[:,0],.05,atol=1e-7) and not flags[:take].any()
                        candidate=(actions[:take].copy(),states[:take+1].copy(),pixels[:take+1].copy())
                        if prefix is None:prefix=candidate
                        else:assert all(np.array_equal(x,y) for x,y in zip(prefix,candidate))
                        assert array_hash(states[take])==item['takeover_state_sha256']
                        assert array_hash(pixels[take])==item['takeover_rgb_sha256']
                        for i in range(n):
                            restore_reference(task,post[i]);s=scene(task)
                            assert s['success']==bool(flags[i])==meta[i]['native_success']
                            assert s['grasp']==meta[i]['native_grasp']
                            distance=float(np.linalg.norm(s['eef'][:3,3]-s['nut'][:3,3]))
                            assert abs(distance-meta[i]['hand_distance_m'])<1e-7
                        total_flags+=n
                        strict=all(r['native_success'] and not r['native_grasp'] and r['open_ticks']>=12
                                   and r['hand_distance_m']>.08 for r in meta[-3:])
                        assert strict==item['qualified_success']
                        for i in sorted({take,min(n-1,take+10),n-1}):
                            restore_reference(task,states[i]);image=runtime.image()
                            rgb_errors.append(float(np.abs(image.astype(float)-pixels[i].astype(float)).mean()))
                        # Count decoded frames, rather than trusting duration metadata.
                        probe=json.loads(subprocess.check_output(['ffprobe','-v','error','-select_streams','v:0','-count_frames',
                            '-show_entries','stream=nb_read_frames,width,height','-of','json',str(path.with_suffix('.mp4'))],text=True))['streams'][0]
                        assert int(probe['nb_read_frames'])==n+1 and probe['width']==probe['height']==224
                        trace_checks.append(dict(takeover_id=row['takeover_id'],arm=item['arm'],steps=n,
                            trace_sha256=item['trace_sha256'],video_sha256=item['video_sha256'],native_flags_reproduced=n,
                            strict_completion=strict,video_frames=n+1))
                        if gate['passed'] and row['takeover_id'] in selected:
                            arm=item['arm'];data=prepared[arm];h=handles[arm];offset=data['offset'];length=n+1
                            h['pixels'].resize(offset+length,axis=0);h['pixels'][offset:offset+length]=pixels
                            h['action'].resize(offset+length,axis=0);h['action'][offset:offset+n]=actions;h['action'][offset+n]=0
                            eligible=np.arange(take,n-4,dtype=np.int64)
                            assert len(eligible)>0 and eligible.max()+5<=n
                            data['offsets'].append(offset);data['lengths'].append(length);data['starts'].extend((eligible+offset).tolist())
                            # Pair-identity seed gives both arms the same crop sequence
                            # at equal continuation offsets, independent of trace length.
                            data['banks'].append(np.asarray([frame_crop_bank(DATASET_SHA256,row['takeover_id'],i-take) for i in range(length)],np.uint8))
                            data['inventory'].append(dict(takeover_id=row['takeover_id'],episode_id=episode,offset=offset,
                                frames=length,takeover_step=take,eligible_starts=(eligible+offset).tolist()))
                            data['offset']+=length
                arms={r['arm']:r for r in row['pair']}
                review_pairs.append(dict(takeover_id=row['takeover_id'],partition='train',takeover_step=take,
                    reset_video=str(Path(arms['reset']['path']).with_suffix('.mp4')),
                    progress_video=str(Path(arms['progress']['path']).with_suffix('.mp4'))))
                atomic_json(out/'progress.json',dict(verified_cases=len(review_pairs),last_planned_case=ordinal,
                    native_flags_reproduced=total_flags,updated_at=utc_now()))
        finally:
            runtime.close()
            for arm,h in handles.items():
                data=prepared[arm];h.create_dataset('ep_offset',data=data['offsets']);h.create_dataset('ep_len',data=data['lengths']);h.close()
    assert rgb_errors and np.median(rgb_errors)<5 and max(rgb_errors)<8,'Source RGB/state alignment failed'
    for arm,data in prepared.items():
        np.save(out/(arm+'_eligible_starts.npy'),np.asarray(data['starts'],np.int64))
        np.save(out/(arm+'_crop_bank.npy'),np.concatenate(data['banks']))
        atomic_json(out/(arm+'_inventory.json'),data['inventory'])
    atomic_json(out/'trace_checks.json',trace_checks)
    review_status='insufficient_pairs'
    if len(review_pairs)>=40:
        public,key=make_assignments(review_pairs,seed=20261024,count=40)
        web=out/'review';web.mkdir();(web/'media').mkdir();atomic_json(web/'review.json',public)
        atomic_json(out/'private_review_key.json',key);shutil.copyfile(ROOT/'scripts/rich/rss_review.html',web/'index.html')
        for row in key['assignments']:
            for side,path in row['sources'].items():shutil.copyfile(path,web/'media'/f"{row['case_id']}_{side}.mp4")
        atomic_json(out/'review_files.json',{str(p.relative_to(web)):dict(sha256=file_sha256(p),bytes=p.stat().st_size) for p in web.rglob('*') if p.is_file()})
        review_status='ready_pending_human'
    files={p.name:dict(sha256=file_sha256(p),bytes=p.stat().st_size) for p in out.iterdir() if p.is_file() and p.name not in ('manifest.json','progress.json')}
    size=sum(p.stat().st_size for p in root.rglob('*') if p.is_file())
    assert size<=12*1024**3,'Incremental storage reservation exceeded; no fitting'
    atomic_json(out/'manifest.json',dict(status='passed' if gate['passed'] else 'source_gate_failed',
        source_gate=gate,verified_traces=len(trace_checks),native_flags_reproduced=total_flags,
        rendered_rgb_checks=len(rgb_errors),rgb_mae_median=float(np.median(rgb_errors)),rgb_mae_maximum=float(max(rgb_errors)),
        review=review_status,learner_actions_used_as_targets=False,eligible_rows={arm:len(data['starts']) for arm,data in prepared.items()},
        source_statistics_sha256=file_sha256(prepared_root(a.storage)/'action_statistics.json'),
        supplementary_sampling='uniform paired trajectory then uniform eligible expert start',
        files=files,incremental_study_bytes=size,seconds=time.monotonic()-tick,test_access=False,training_submitted=False))
    print(json.dumps(dict(status='complete',source_gate=gate['passed'],review=review_status,native_flags=total_flags)),flush=True)


if __name__=='__main__':main()
