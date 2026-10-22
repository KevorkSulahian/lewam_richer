"""Discarded32-step TRAIN-only native-policy adapter smoke; never a task-success estimate."""
from pathlib import Path
from types import SimpleNamespace
import argparse,json,os,sys
os.environ['CUBLAS_WORKSPACE_CONFIG']=':4096:8'
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
import numpy as np
from lewam.rich_supervision.square import *
from lewam.rich_supervision.provenance import atomic_json,file_sha256


def main():
    import h5py,torch
    from lewam.models.lewam import build_model
    from lewam.rich_supervision.square_policy import make_policy,policy_pixels
    from lewam.rich_supervision.square_runtime import SquareRuntime
    p=argparse.ArgumentParser();p.add_argument('--storage',type=Path,required=True);a=p.parse_args()
    prepared=prepared_root(a.storage);split=json.loads((prepared/'split.json').read_text());stats=json.loads((prepared/'action_statistics.json').read_text())
    from hydra import initialize_config_dir,compose
    import scripts.train_lewam as native
    torch.set_num_threads(8);torch.set_num_interop_threads(4);torch.manual_seed(FIT_SEED)
    torch.backends.cudnn.benchmark=False;torch.backends.cudnn.deterministic=True;torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    with initialize_config_dir(version_base='1.3',config_dir=str(ROOT/'configs/train')):
        cfg=compose(config_name='tc',overrides=[f'dataset_path={prepared/"square.h5"}',f'run_name={RUN_ID}'])
    config={**native.model_config(cfg,7),'action_mean':stats['action_mean'],'action_std':stats['action_std']}
    model=build_model(config).cuda().eval();noise=[];policy=make_policy(model,config,70007,noise)
    dummy=SimpleNamespace(num_envs=1,action_space=SimpleNamespace(shape=(1,7)));records=[]
    with h5py.File(a.storage/'datasets/square/ph/demo_v15.hdf5','r') as source:
        runtime=SquareRuntime(json.loads(source['data'].attrs['env_args']))
        for key in split['partitions']['train'][:2]:
            group=source['data'][key];image=runtime.reset(group.attrs['model_file'],group['states'][0])
            policy.set_env(dummy);policy.episode_id=key;policy.replans=0;hashes=[]
            for step in range(16):
                action=policy.get_action(dict(pixels=policy_pixels(image),terminated=np.zeros(1,bool)))[0]
                assert action.shape==(7,) and np.isfinite(action).all();image,_=runtime.step(np.clip(action,-1,1));hashes.append(array_hash(image))
            records.append(dict(episode_id=key,steps=16,replans=policy.replans,image_hashes=hashes))
        runtime.close()
    result=dict(status='passed',discarded_weights=True,training_episodes_only=True,scored_rollouts=0,steps=32,records=records,
        noise=noise,native_policy_sha256=file_sha256(ROOT/'lewam/eval/policy.py'),adapter_sha256=file_sha256(ROOT/'lewam/rich_supervision/square_policy.py'))
    atomic_json(output_root(a.storage)/'policy_smoke.json',result);print(json.dumps(dict(status='passed',steps=32,scored_rollouts=0)),flush=True)


if __name__=='__main__':main()
