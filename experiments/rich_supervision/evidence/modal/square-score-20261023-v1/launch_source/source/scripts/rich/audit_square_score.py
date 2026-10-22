"""Checkpoint/loss reproduction and real-pixel policy-buffer parity; no fitting."""
from pathlib import Path
from types import SimpleNamespace
import argparse,json,os,sys
os.environ['CUBLAS_WORKSPACE_CONFIG']=':4096:8'
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
import numpy as np
from lewam.rich_supervision.square import policy_name,output_root as original_root
from lewam.rich_supervision.square_score import *
from lewam.rich_supervision.provenance import atomic_json,file_sha256,utc_now

def main():
    import torch
    from lewam.rich_supervision.square_training import Experiment
    from lewam.rich_supervision.square_policy import make_policy as original_policy,policy_pixels
    from lewam.rich_supervision.square_score_policy import make_policy
    from lewam.rich_supervision.reproducibility import state_hash
    p=argparse.ArgumentParser();p.add_argument('--storage',type=Path,required=True);a=p.parse_args()
    old=original_root(a.storage);assert json.loads((old/'controller_summary.json').read_text())['status']=='passed'
    e=Experiment(a.storage);checkpoints={}
    for arm in ARMS:
        folder=a.storage/'checkpoints'/policy_name(arm);cfg=json.loads((folder/'lewam_config.json').read_text());assert cfg==e.model_cfg
        history=json.loads((old/'fits'/arm/'history.json').read_text())
        for number in (60,90,120):
            path=folder/('lewam_best.pt' if number==120 else f'pass_{number}.pt')
            state=torch.load(path,map_location='cuda',weights_only=True);e.model.load_state_dict(state,strict=True)
            assert all(torch.isfinite(v).all() for v in state.values())
            validation,count=e.validate();assert count==4390
            expected=history[number-1]['validation']
            for term in ('act','state','reg','zstd'):assert np.isclose(validation[term],expected[term],rtol=1e-5,atol=1e-5),(arm,number,term)
            checkpoints[f'{arm}_p{number}']=dict(path=str(path),sha256=file_sha256(path),state_sha256=state_hash(state),
                config_sha256=file_sha256(folder/'lewam_config.json'),losses={k:validation[k] for k in ('act','state','reg','zstd')},validation_rows=count)
    e.hook.remove();e.model.encoder.crop_size=202;e.model.eval()
    first=next(ep for ep in e.split['episodes'] if ep['episode_id'] in e.split['partitions']['train'])
    inputs=[policy_pixels(e.frames[first['offset']+i].permute(1,2,0).numpy()) for i in range(32)]
    env=SimpleNamespace(num_envs=1,action_space=SimpleNamespace(shape=(1,7)));original_trace=[]
    old_policy=original_policy(e.model,e.model_cfg,70007,original_trace);old_policy.set_env(env);old_policy.episode_id=first['episode_id'];old_policy.replans=0
    expected_actions=[old_policy.get_action(dict(pixels=image,terminated=np.zeros(1,bool))) for image in inputs]
    probes={}
    for execute in (5,2,1):
        trace=[];policy=make_policy(e.model,e.model_cfg,70007,trace,execute);policy.set_env(env);policy.episode_id=first['episode_id'];policy.replans=0
        actions=[policy.get_action(dict(pixels=image,terminated=np.zeros(1,bool))) for image in inputs]
        assert len(trace)==int(np.ceil(32/execute)) and np.isfinite(actions).all()
        assert all(row['environment_step']==row['replan']*execute for row in trace)
        assert all(trace[0][k]==original_trace[0][k] for k in ('noise_sha256','proposal_sha256'))
        assert np.array_equal(actions[0],expected_actions[0])
        if execute==5:
            assert np.array_equal(actions,expected_actions)
            assert [{k:v for k,v in row.items() if k!='environment_step'} for row in trace]==original_trace
        probes[str(execute)]=dict(input_frames=32,replans=len(trace),first_action_exact=True,execute5_full_actions_exact=execute==5)
    result=dict(status='passed',created_at=utc_now(),run_id=RUN_ID,checkpoints=checkpoints,policy_probes=probes,
        split_sha256=e.split['sha256'],contract_sha256=file_sha256(ROOT/'experiments/rich_supervision/SQUARE_SCORE_RUN.md'),
        new_training_updates=0,test_evaluated=False,source_sha256=file_sha256(Path(__file__)))
    atomic_json(output_root(a.storage)/'checkpoint_verification.json',result);print(json.dumps(dict(status='passed',checkpoints=len(checkpoints),policy_probes=probes)),flush=True)

if __name__=='__main__':main()
