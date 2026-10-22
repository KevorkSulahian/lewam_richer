"""Frozen checkpoint/cadence candidate, validation only; no fitting or TEST access."""
from pathlib import Path
from types import SimpleNamespace
import argparse
import json
import os
import subprocess
import sys
import time
os.environ['CUBLAS_WORKSPACE_CONFIG']=':4096:8'
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
import numpy as np
from lewam.rich_supervision.square import *
from lewam.rich_supervision.square_score import RUN_ID,output_root,case_by_id,checkpoint_key
from lewam.rich_supervision.provenance import atomic_json,file_sha256,utc_now


def main():
    import h5py,torch
    from lewam.models.lewam import build_model
    from lewam.rich_supervision.square_policy import policy_pixels
    from lewam.rich_supervision.square_score_policy import make_policy
    from lewam.rich_supervision.square_runtime import SquareRuntime
    from lewam.rich_supervision.replay import array_sha256
    from scripts.rich.diagnose_replay import controller_values,HIDDEN
    from lewam.rich_supervision.splits import validate_split
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--storage',type=Path,required=True)
    p.add_argument('--case-id',required=True);p.add_argument('--partition',choices=['validation'],default='validation')
    a=p.parse_args();case=case_by_id(a.case_id);a.arm=case['arm'];a.flow_seed=case['flow_seed'];number=case['pass_number'];execute=case['execute']
    root=output_root(a.storage);prepared=prepared_root(a.storage)
    checked=json.loads((root/'checkpoint_verification.json').read_text());assert checked['status']=='passed'
    split=json.loads((prepared/'split.json').read_text());validate_split(split)
    assert checked['contract_sha256']==file_sha256(ROOT/'experiments/rich_supervision/SQUARE_SCORE_RUN.md')
    assert a.partition=='validation'
    keys=split['partitions'][a.partition];require_partition(split,keys,a.partition)
    assert len(keys)==30
    out=root/'evaluations'/a.case_id;out.mkdir(parents=True,exist_ok=False)
    checkpoint=a.storage/'checkpoints'/policy_name(a.arm);entry=checked['checkpoints'][checkpoint_key(case)];expected=entry['sha256'];weights=Path(entry['path'])
    assert file_sha256(weights)==expected
    torch.set_num_threads(8);torch.set_num_interop_threads(4);torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark=False;torch.backends.cudnn.deterministic=True
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    assert file_sha256(checkpoint/'lewam_config.json')==entry['config_sha256']
    config=json.loads((checkpoint/'lewam_config.json').read_text());assert config['goal_type']=='none'
    model=build_model(config).cuda().eval();model.load_state_dict(torch.load(weights,map_location='cuda',weights_only=True),strict=True)
    noise=[]
    policy=make_policy(model,config,a.flow_seed,noise,execute)
    dummy=SimpleNamespace(num_envs=1,action_space=SimpleNamespace(shape=(1,7)))
    rows=[];tick=time.monotonic();videos={};inventory={r['episode_id']:r for r in split['episodes']}
    with h5py.File(a.storage/'datasets/square/ph/demo_v15.hdf5','r') as source:
        metadata=json.loads(source['data'].attrs['env_args']);runtime=SquareRuntime(metadata)
        for key in keys:
            episode=inventory[key];group=source['data'][key];state=np.asarray(group['states'][0]);xml=group.attrs['model_file']
            assert array_hash(state)==episode['initial_state_sha256'] and __import__('hashlib').sha256(xml.encode()).hexdigest()==episode['model_xml_sha256']
            constructor_seed=81000+episode['ep_idx'];image=runtime.reset(xml,state,seed=constructor_seed)
            assert array_hash(image)==episode['initial_rgb_sha256'],'Held-out initialization RGB differs from frozen source fingerprint'
            initial=dict(state=array_sha256(runtime.state()),rgb=array_hash(image),controller={k:array_sha256(v) for k,v in controller_values(runtime).items()},
                         hidden={k:array_sha256(np.asarray(getattr(runtime.env.env.sim.data,k))) for k in HIDDEN if hasattr(runtime.env.env.sim.data,k)},
                         source_state_sha256=episode['initial_state_sha256'],source_xml_sha256=episode['model_xml_sha256'],constructor_seed=81000,reset_seed=constructor_seed)
            policy.set_env(dummy);policy.episode_id=key;policy.replans=0
            filename=f'{key}.mp4';video=out/filename
            writer=subprocess.Popen(['ffmpeg','-v','error','-y','-f','rawvideo','-pix_fmt','rgb24','-s','224x224','-r','20','-i','pipe:0',
                '-an','-c:v','libx264','-preset','veryfast','-crf','22','-threads','1','-movflags','+faststart',str(video)],stdin=subprocess.PIPE)
            actions=[];raw_actions=[];states=[];post=[];flags=[];inputs=[];writer.stdin.write(image.tobytes())
            try:
                for step in range(400):
                    pixels=policy_pixels(image)
                    action=np.asarray(policy.get_action(dict(pixels=pixels,terminated=np.zeros(1,bool))))[0]
                    assert np.isfinite(action).all();raw_actions.append(action.copy());action=np.clip(action,-1,1)
                    states.append(runtime.state());inputs.append(array_hash(image));actions.append(action)
                    image,success=runtime.step(action);post.append(runtime.state());flags.append(success);writer.stdin.write(image.tobytes())
                    if success:break
            finally:writer.stdin.close();assert writer.wait(timeout=30)==0
            trace=out/f'{key}.npz';np.savez_compressed(trace,actions=np.asarray(actions),raw_actions=np.asarray(raw_actions),states=np.asarray(states),
                post_states=np.asarray(post),success=np.asarray(flags,bool),input_rgb_sha256=np.asarray(inputs,dtype='S64'))
            rows.append(dict(episode_id=key,success=any(flags),steps=len(flags),budget=400,initial=initial,
                trace_sha256=file_sha256(trace),video_sha256=file_sha256(video),video_frames=len(flags)+1))
            videos[filename]=dict(sha256=file_sha256(video),bytes=video.stat().st_size,frames=len(flags)+1)
            atomic_json(out/'progress.json',dict(completed_episodes=len(rows),successes=sum(r['success'] for r in rows),updated_at=utc_now()))
            print(json.dumps(dict(arm=a.arm,partition=a.partition,flow_seed=a.flow_seed,episode=key,success=any(flags))),flush=True)
        runtime.close()
    atomic_json(out/'noise_trace.json',noise)
    result=dict(status='passed',run_id=RUN_ID,case_id=a.case_id,pass_number=number,execute=execute,new_training_updates=0,arm=a.arm,partition=a.partition,flow_seed=a.flow_seed,episodes=len(rows),
        successes=sum(r['success'] for r in rows),episode_successes=[r['success'] for r in rows],records=rows,videos=videos,
        checkpoint_sha256=expected,config_sha256=file_sha256(checkpoint/'lewam_config.json'),split_sha256=split['sha256'],
        noise_sha256=file_sha256(out/'noise_trace.json'),test_evaluated=False,seconds=time.monotonic()-tick,
        source_sha256={str(p.relative_to(ROOT)):file_sha256(p) for p in [Path(__file__),ROOT/'lewam/eval/policy.py',ROOT/'lewam/rich_supervision/square_policy.py',ROOT/'lewam/rich_supervision/square_score_policy.py',ROOT/'lewam/rich_supervision/square_runtime.py']})
    atomic_json(out/'outcome.json',result);print(json.dumps(dict(status='passed',successes=result['successes'],episodes=len(rows))),flush=True)


if __name__=='__main__':main()
