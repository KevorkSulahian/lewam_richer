"""Prospective development evaluator; never invoked by the fit runner."""
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import torch
from lewam.eval.policy import LeWAMPolicy
from lewam.train.utils import _IMG_MEAN,_IMG_STD
from .action_history_policy import ActionHistoryPolicy


def evaluate_case(model, cfg, runtime, demo, case, output, *, history, write_receipt):
    """One single-use case. Any partial directory blocks automatic replay."""
    import imageio.v2 as imageio
    output=Path(output);output.mkdir(parents=True,exist_ok=False)
    state=np.asarray(demo['states'][0],dtype=np.float64)
    xml=demo.attrs['model_file']
    if hashlib.sha256(state.tobytes()).hexdigest()!=case['state_sha256']:
        raise ValueError('Development start state changed')
    if hashlib.sha256(xml.encode()).hexdigest()!=case['xml_sha256']:
        raise ValueError('Development model XML changed')
    write_receipt(output/'intent.json',case)
    device=next(model.parameters()).device
    policy=(ActionHistoryPolicy(model,cfg,frameskip=5,action_dim=7,num_exec_actions=2,flow_seed=case['flow_seed'])
        if history else LeWAMPolicy(model.native,cfg,frameskip=5,action_dim=7,num_exec_actions=2,flow_seed=case['flow_seed']))
    policy.set_env(SimpleNamespace(num_envs=1,action_space=SimpleNamespace(shape=(1,7))))
    actions=[];states=[];success=False
    image=runtime.reset(xml,state,seed=case['environment_seed'])
    video=imageio.get_writer(output/'video.mp4',fps=20,codec='libx264',macro_block_size=1)
    try:
        video.append_data(image)
        with torch.no_grad():
            for step in range(case['horizon']):
                pixels=torch.from_numpy(np.ascontiguousarray(image[11:213,11:213])).permute(2,0,1).to(device).float()[None]/255
                info={policy.view_keys[0]:(pixels-_IMG_MEAN.to(device))/_IMG_STD.to(device)}
                commands=np.clip(policy.get_action(info),-1,1).astype(np.float32)
                states.append(runtime.state());actions.append(commands[0].copy())
                if history:
                    image,success=policy.step_and_acknowledge(lambda applied:runtime.step(applied[0]),commands)
                else:image,success=runtime.step(commands[0])
                video.append_data(image)
                if success:break
        np.savez_compressed(output/'trace.npz',actions=np.asarray(actions),states=np.asarray(states),final_state=runtime.state())
        result=dict(case=case,success=bool(success),steps=len(actions),status='completed')
        write_receipt(output/'outcome.json',result)
        return result
    except Exception as exc:
        np.savez_compressed(output/'partial_trace.npz',actions=np.asarray(actions),states=np.asarray(states))
        write_receipt(output/'failure.json',dict(error=f'{type(exc).__name__}: {exc}',attempted_steps=len(actions)))
        raise
    finally:video.close()
