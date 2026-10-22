"""Native policy wrapper with a declared action execution count; no extra inputs."""
from lewam.eval.policy import LeWAMPolicy
from .coverage import episode_action_noise
from .replay import array_sha256

def make_policy(model,config,flow_seed,noise_trace,execute):
    if execute not in (1,2,5):raise ValueError('Undeclared execution count')
    class Policy(LeWAMPolicy):
        def _prepare_info(self,info):return info
        def _propose(self,info,replan,history,pad):
            assert replan==[0]
            draw,seeds=episode_action_noise(self.model,[self.episode_id],flow_seed,[self.replans],self.device)
            result=self.model.predict_actions(history,pad,action_noise=draw)
            noise_trace.append(dict(episode_id=self.episode_id,replan=self.replans,environment_step=int(self._step[0]),seed=seeds[0],
                noise_sha256=array_sha256(draw.cpu().numpy()),proposal_sha256=array_sha256(result.cpu().numpy())))
            self.replans+=1
            return result[:,:execute]
    return Policy(model,config,5,7,num_exec_actions=execute)
