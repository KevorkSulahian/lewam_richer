"""The native policy, with explicit pixel normalization and episode-isolated flow draws."""
import torch
from lewam.eval.policy import LeWAMPolicy
from lewam.train.utils import _IMG_MEAN,_IMG_STD
from .coverage import episode_action_noise
from .replay import array_sha256


def policy_pixels(image):
    pixels=torch.from_numpy(image.copy()).permute(2,0,1).unsqueeze(0).float()/255
    return (pixels-_IMG_MEAN)/_IMG_STD


def make_policy(model,config,flow_seed,noise_trace):
    class Policy(LeWAMPolicy):
        def _prepare_info(self,info):return info
        def _propose(self,info,replan,history,pad):
            assert replan==[0]
            draw,seeds=episode_action_noise(self.model,[self.episode_id],flow_seed,[self.replans],self.device)
            result=self.model.predict_actions(history,pad,action_noise=draw)
            noise_trace.append(dict(episode_id=self.episode_id,replan=self.replans,seed=seeds[0],
                noise_sha256=array_sha256(draw.cpu().numpy()),proposal_sha256=array_sha256(result.cpu().numpy())))
            self.replans+=1
            return result[:,:5]
    return Policy(model,config,5,7,num_exec_actions=5)
