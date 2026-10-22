"""Square simulator adapter, preserving each source XML and controller metadata."""
import json
import random
import numpy as np
from .square import geometry_target


class SquareRuntime:
    def __init__(self, metadata, seed=81000):
        import robomimic.utils.obs_utils as obs_utils
        from robomimic.utils.env_utils import create_env_from_metadata
        from robosuite.environments.base import MujocoEnv
        from .replay import seeded_base_initializer
        obs_utils.initialize_obs_modality_mapping_from_dict({'rgb':['agentview_image'], 'low_dim':[]})
        metadata=json.loads(json.dumps(metadata))
        kw=metadata['env_kwargs']
        assert metadata['env_name']=='NutAssemblySquare' and kw['control_freq']==20
        kw.update(camera_names=['agentview'], camera_heights=224, camera_widths=224,
                  camera_depths=False, use_camera_obs=True)
        random.seed(seed);np.random.seed(seed)
        original=MujocoEnv.__init__
        MujocoEnv.__init__=seeded_base_initializer(original,lambda:0,seed)
        try:self.env=create_env_from_metadata(env_meta=metadata,render=False,render_offscreen=True,use_image_obs=True)
        finally:MujocoEnv.__init__=original
        self.metadata=metadata
        self.env.reset()
        assert self.env.action_dimension==7

    def reset(self, xml, state, seed=81000):
        random.seed(seed);np.random.seed(seed)
        self.env.reset_to({'model':xml,'states':np.asarray(state,dtype=np.float64)})
        # The OSC nullspace target must follow the restored robot pose.
        for robot in self.env.env.robots:
            controller=getattr(robot,'composite_controller',None)
            controllers=list((getattr(controller,'part_controllers',{}) or {}).values())
            direct=getattr(robot,'controller',None)
            if direct is not None:controllers.append(direct)
            for part in controllers:
                if hasattr(part,'update_initial_joints'):part.update_initial_joints(robot._joint_positions)
        return self.image()

    def restore(self,state):
        self.env.reset_to({'states':np.asarray(state,dtype=np.float64)})

    def image(self):
        value=np.asarray(self.env.render(mode='rgb_array',height=224,width=224,camera_name='agentview'))
        assert value.shape==(224,224,3) and value.dtype==np.uint8
        return value.copy()

    def state(self):return np.asarray(self.env.get_state()['states']).copy()

    def success(self):return bool(self.env.is_success()['task'])

    def geometry(self):
        sim=self.env.env.sim;model=sim.model;data=sim.data
        nut=model.body_name2id('SquareNut_main');peg=model.body_name2id('peg1')
        site=self.env.env.robots[0].eef_site_id
        if isinstance(site,dict):site=site['right']
        return geometry_target(data.body_xpos[nut],data.body_xpos[peg],data.site_xpos[site],
                               data.body_xmat[nut],data.body_xmat[peg])

    def step(self,action):
        action=np.asarray(action,dtype=np.float32)
        assert action.shape==(7,) and np.isfinite(action).all() and np.max(np.abs(action))<=1.000001
        self.env.step(action)
        return self.image(),self.success()

    def close(self):
        close=getattr(self.env.env,'close',None)
        if close:close()
