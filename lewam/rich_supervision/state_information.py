"""Causal privileged-observation contract; NumPy only, no cloud or model imports."""
from dataclasses import dataclass
from collections import deque
import numpy as np

VERSION='square-physical-state-v1'
SCENE_KEYS={'eef_pose','nut_pose','peg_pose','arm_qpos','arm_qvel','gripper_qpos','gripper_qvel','grasp'}
FEATURE_DIM=59
DISCRETE=np.asarray([45,46,47,48,49,50,58])


def _array(value,shape,name):
    result=np.asarray(value,dtype=np.float64)
    if result.shape!=shape or not np.isfinite(result).all():raise ValueError(f'Invalid {name}: expected finite {shape}')
    return result


def _pose(value,name):
    result=_array(value,(4,4),name);rotation=result[:3,:3]
    if not np.allclose(result[3],[0,0,0,1],atol=1e-8,rtol=0) or not np.allclose(rotation.T@rotation,np.eye(3),atol=1e-6,rtol=0) or not np.isclose(np.linalg.det(rotation),1,atol=1e-6,rtol=0):
        raise ValueError(f'{name} must be a proper rigid pose')
    return result


def relative_pose_features(reference,pose):
    """Translation in reference frame plus first two rotation columns (no Euler wrap)."""
    reference=_pose(reference,'reference');pose=_pose(pose,'pose')
    rotation=reference[:3,:3].T@pose[:3,:3]
    translation=reference[:3,:3].T@(pose[:3,3]-reference[:3,3])
    return np.concatenate([translation,rotation[:,0],rotation[:,1]])


def scene_features(scene,grasps,grasp_valid,previous_action=None):
    if set(scene)!=SCENE_KEYS:raise ValueError('Scene schema mismatch; no labels, success flags, teacher phase or future data accepted')
    if not isinstance(scene['grasp'],(bool,np.bool_)):raise ValueError('Grasp must be Boolean')
    history=_array(grasps,(3,),'grasp history');valid=_array(grasp_valid,(3,),'grasp mask')
    if not np.isin(history,[0,1]).all() or not np.isin(valid,[0,1]).all() or np.any(history[valid==0]):raise ValueError('Invalid masked contact history')
    if not valid[-1] or history[-1]!=int(scene['grasp']):raise ValueError('Contact history must include the current observation')
    has_action=previous_action is not None
    action=_array(previous_action if has_action else np.zeros(7),(7,),'previous executed action')
    if np.max(np.abs(action))>1.000001:raise ValueError('Use previous executed/clipped raw action')
    features=np.concatenate([
        relative_pose_features(scene['eef_pose'],scene['nut_pose']),
        relative_pose_features(scene['peg_pose'],scene['nut_pose']),
        relative_pose_features(scene['peg_pose'],scene['eef_pose']),
        _array(scene['arm_qpos'],(7,),'arm qpos'),_array(scene['arm_qvel'],(7,),'arm qvel'),
        _array(scene['gripper_qpos'],(2,),'gripper qpos'),_array(scene['gripper_qvel'],(2,),'gripper qvel'),
        history,valid,action,[int(has_action)]])
    assert features.shape==(FEATURE_DIM,)
    return features.astype(np.float32)


class CausalStateHistory:
    """Observe BEFORE action, record executed action, then observe the next step.

    The two feature histories align to native image rows t-1,t. No cross-episode
    state or future action can silently enter the next observation.
    """
    def __init__(self):self.reset(None)
    def reset(self,episode):
        self.episode=episode;self.step=-1;self.awaiting_action=False;self.action=None
        self.grasps=deque(maxlen=3);self.features=deque(maxlen=2)
    def observe(self,episode,step,scene):
        if self.episode is None:raise ValueError('Explicit episode reset required')
        if episode!=self.episode or isinstance(step,bool) or not isinstance(step,(int,np.integer)) or step!=self.step+1 or self.awaiting_action:
            raise ValueError('Noncausal, skipped, duplicated or cross-episode observation')
        # Construct first, mutate only after validation succeeds.
        current=list(self.grasps)+[scene.get('grasp')];current=current[-3:]
        valid=[0]*(3-len(current))+[1]*len(current);values=[0]*(3-len(current))+current
        feature=scene_features(scene,values,valid,self.action)
        self.grasps.append(bool(scene['grasp']));self.features.append(feature);self.step=int(step);self.awaiting_action=True
        pad=np.asarray([len(self.features)==1,False],bool)
        rows=[np.zeros(FEATURE_DIM,np.float32),self.features[0]] if len(self.features)==1 else list(self.features)
        return np.stack(rows),pad
    def record_action(self,action):
        if not self.awaiting_action:raise ValueError('Observe first; exactly one executed action per step')
        action=_array(action,(7,),'executed action')
        if np.max(np.abs(action))>1.000001:raise ValueError('Record clipped executed action, not a proposal')
        self.action=action.copy();self.awaiting_action=False


@dataclass(frozen=True)
class TrainStateStatistics:
    mean: np.ndarray
    std: np.ndarray
    episodes: tuple
    rows: int

    @classmethod
    def fit(cls,values,episode_ids,allowed_train_ids):
        values=np.asarray(values,dtype=np.float64);ids=list(episode_ids);allowed=set(allowed_train_ids)
        if values.ndim!=2 or values.shape[1]!=FEATURE_DIM or len(values)!=len(ids) or not len(values) or not np.isfinite(values).all():raise ValueError('Invalid feature rows')
        if not allowed or not set(ids)<=allowed:raise ValueError('Normalization may use approved TRAIN episodes only')
        if not np.isin(values[:,DISCRETE],[0,1]).all():raise ValueError('Invalid binary feature')
        mean=values.mean(0);std=values.std(0);std[std<1e-6]=1
        mean[DISCRETE]=0;std[DISCRETE]=1
        return cls(mean,std,tuple(sorted(set(ids))),len(values))
    def transform(self,values):
        values=np.asarray(values,dtype=np.float64)
        if values.ndim<1 or values.shape[-1]!=FEATURE_DIM or not np.isfinite(values).all():raise ValueError('Invalid state input')
        if not np.isin(values[...,DISCRETE],[0,1]).all():raise ValueError('Invalid binary feature')
        return ((values-self.mean)/self.std).astype(np.float32)


def classify_effect_interval(lower,upper,minimum_gain=.05):
    """Decisions conditional on a prespecified paired interval; never universal proof."""
    if not np.isfinite([lower,upper,minimum_gain]).all() or not -1<=lower<=upper<=1 or not 0<minimum_gain<=1:raise ValueError('Invalid fractional effect interval')
    conclusion=('meaningful_gain_supported' if lower>=minimum_gain else
        'meaningful_gain_ruled_out_under_protocol' if upper<minimum_gain else 'inconclusive_for_meaningful_gain')
    return dict(conclusion=conclusion,positive_effect_supported=lower>0,negative_effect_supported=upper<0,
        minimum_gain=minimum_gain,universal_no_information_benefit_proved=False)
