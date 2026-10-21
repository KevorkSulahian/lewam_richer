"""Whole-pass coverage and temporal contracts, independent of Torch/Modal."""
import numpy as np
from .recovery_fitting import temporal_rows

RUN_ID='recovery-location-fullpass-20261021-v1'
REFERENCE_RUN='self-recovery-20261021-v1'
FLOW_SEEDS=(70007,170007)
ARMS=('recovery','combined')
PASSES=10
BATCH_SIZE=64


def pass_order(count, epoch, seed=7):
    from .transforms import stable_seed
    if count<1 or not 0<=epoch<PASSES:raise ValueError('Invalid complete-pass schedule')
    return np.random.default_rng(stable_seed(seed,epoch,'recovery-location-fullpass')).permutation(count)


def check_coverage(exposures, completed_passes):
    exposures=np.asarray(exposures)
    if exposures.ndim!=1 or not len(exposures) or not np.all(exposures==completed_passes):
        raise ValueError('Every eligible action-start row must be seen exactly once per complete pass')
    return dict(examples=len(exposures),completed_passes=completed_passes,
        minimum_exposure=int(exposures.min()),maximum_exposure=int(exposures.max()),
        total_presentations=int(exposures.sum()))


def action_windows(episodes):
    """Map every valid action row to a packed image index without crossing episodes."""
    history=[];pad=[];actions=[];valid=[];current=[];identity=[]
    for episode in episodes:
        offset,count=episode['image_offset'],episode['frame_count']
        for row in range(count-1):
            h,p,a,v,_,_=temporal_rows(count,row)
            history.append(np.asarray(h)+offset);pad.append(p);actions.append(np.asarray(a)+offset)
            valid.append(v);current.append(row+offset);identity.append([episode['identity'],row])
    return dict(history=np.asarray(history,np.int64),history_pad=np.asarray(pad,bool),
        action_rows=np.asarray(actions,np.int64),action_valid=np.asarray(valid,bool),
        current=np.asarray(current,np.int64),identities=identity)


def tail_encode(encoder, middle):
    """Native ResNetEncoder suffix, preserving the original parameter names/state."""
    import torch
    fmap=encoder.kp_conv(encoder.trunk[7](middle))
    _,_,height,width=fmap.shape
    weights=fmap.flatten(2).softmax(-1)
    xs=torch.linspace(-1.,1.,width,device=fmap.device)
    ys=torch.linspace(-1.,1.,height,device=fmap.device)
    features=torch.cat([(weights*xs.repeat(height)).sum(-1),
                        (weights*ys.repeat_interleave(width)).sum(-1)],dim=-1)
    return encoder.projector(features)


def trainable(name):
    return not name.startswith('encoder.') or name.startswith(('encoder.trunk.7.','encoder.kp_conv.','encoder.projector.'))


def make_head():
    from torch import nn
    return nn.Sequential(nn.Linear(192,128),nn.SiLU(),nn.Linear(128,15))


def location_metrics(prediction,target):
    delta=(prediction-target).detach().abs()
    return dict(scaled_geometry_mae=float(delta.mean()),
        translation_mae_cm=float(delta[:,[0,1,2,6,7,8]].mean())*10)


def location_anchor(student,teacher,history,teacher_history,pad,target,valid):
    """Velocity preservation with each encoder's own same-image histories."""
    import torch
    count=min(16,len(history));history=history[:count];teacher_history=teacher_history[:count]
    pad,target,valid=pad[:count],target[:count],valid[:count]
    device=history.device;tau=torch.rand(count,device=device)
    noisy=torch.lerp(torch.randn_like(target),target,tau[:,None,None])
    clean=torch.zeros(count,student.n_clean_actions,student.action_raw_dim,device=device)
    state=torch.zeros(count,student.n_state_tokens,student.z_dim,device=device)
    one=torch.ones(count,device=device);was_training=student.training;student.eval()
    try:
        with torch.no_grad():desired,_=teacher.forward_mot(teacher_history,pad,clean,noisy,state,tau,one)
        predicted,_=student.forward_mot(history,pad,clean,noisy,state,tau,one)
        return student._masked_mse(predicted,desired,valid)
    finally:student.train(was_training);student.encoder.eval()
