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
