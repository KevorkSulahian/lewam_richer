"""Experimental reference-relative flow-error preference surrogate.

Not a likelihood, DPO implementation, or evidence that the proposal would fail.
Callers supply matched-noise/time per-example teacher/student flow MSE values.
"""
import torch
import torch.nn.functional as F


def paired_preference_loss(teacher_error, student_error, reference_teacher_error,
                           reference_student_error, eligible, *, beta=1.):
    values=(teacher_error,student_error,reference_teacher_error,reference_student_error)
    if any(x.shape!=teacher_error.shape for x in values) or teacher_error.ndim!=1:
        raise ValueError('Aligned per-example flow errors required')
    if eligible.shape!=teacher_error.shape or eligible.dtype!=torch.bool:
        raise ValueError('Boolean pair eligibility required')
    if beta<=0 or not all(torch.isfinite(x).all() for x in values):
        raise ValueError('Finite errors and positive beta required')
    if not eligible.any():return (teacher_error.sum()+student_error.sum())*0
    margin=(student_error-teacher_error)-(reference_student_error-reference_teacher_error).detach()
    return F.softplus(-beta*margin[eligible]).mean()


def first_action_flow_errors(model, history, history_pad, commands, noise, times):
    """Per-example errors for one observed command; no invented teacher chunk.

    Unobserved future action endpoints are fixed zero placeholders shared by both
    candidates and excluded from the error. This remains a one-command surrogate,
    not a preference over completed action chunks.
    """
    native=model.native
    b=commands.shape[0]
    if commands.shape!=(b,native.action_raw_dim) or noise.shape!=(b,native.num_actions_pred,native.action_raw_dim):
        raise ValueError('One command and native-shaped common noise required')
    if times.shape!=(b,) or not torch.isfinite(times).all() or ((times<0)|(times>1)).any():
        raise ValueError('One finite flow time in [0,1] per example required')
    if native.action_head!='flow' or native.goal_type!='none':
        raise ValueError('Goal-free flow action model required')
    target=torch.zeros_like(noise);target[:,0]=commands
    noisy=torch.lerp(noise,target,times[:,None,None])
    clean=torch.zeros(b,native.n_clean_actions,native.action_raw_dim,device=noise.device,dtype=noise.dtype)
    states=torch.zeros(b,native.n_state_tokens,native.z_dim,device=history.device,dtype=history.dtype)
    prediction,_=native.forward_mot(history,history_pad,clean,noisy,states,times,torch.ones_like(times))
    return (prediction[:,0]-(commands-noise[:,0])).square().mean(dim=-1)


def native_paired_loss(model, reference, batch, teacher, student, eligible, *, seed):
    """Coupled RNG and deterministic forward mode; source receives no gradients."""
    if model is reference:raise ValueError('Separate immutable source reference required')
    training,reference_training=model.training,reference.training
    try:
        model.eval();reference.eval()
        history=model.encode_history(batch['images'],batch['history_pad'])
        with torch.no_grad():reference_history=reference.encode_history(batch['images'],batch['history_pad'])
        generator=torch.Generator(device=teacher.device).manual_seed(seed)
        noise=torch.randn(teacher.shape[0],model.native.num_actions_pred,model.native.action_raw_dim,
                          device=teacher.device,dtype=teacher.dtype,generator=generator)
        times=torch.rand(teacher.shape[0],device=teacher.device,dtype=teacher.dtype,generator=generator)
        current=[first_action_flow_errors(model,history,batch['history_pad'],x,noise,times) for x in (teacher,student)]
        with torch.no_grad():
            baseline=[first_action_flow_errors(reference,reference_history,batch['history_pad'],x,noise,times) for x in (teacher,student)]
        return paired_preference_loss(*current,*baseline,eligible)
    finally:
        model.train(training);reference.train(reference_training)
