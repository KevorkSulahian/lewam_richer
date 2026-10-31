"""Transactional same-observation correction records; no simulator imports."""
import hashlib
import json
from pathlib import Path
import numpy as np


def array_digest(value):
    value = np.ascontiguousarray(value)
    return hashlib.sha256(str(value.dtype).encode()+str(value.shape).encode()+value.tobytes()).hexdigest()


def serializable(value):
    if isinstance(value, np.ndarray): return value.tolist()
    if isinstance(value, np.generic): return value.item()
    if isinstance(value, dict): return {k:serializable(v) for k,v in value.items()}
    if isinstance(value, (list,tuple)): return [serializable(v) for v in value]
    return value


def controller_memory(controller):
    return serializable({k:v for k,v in vars(controller).items() if k != 'ref'})


class PairRecorder:
    """Write intent before execution, acknowledge only the exact applied command.

    A pending intent blocks a second record. Partial steps remain visible and
    cannot silently become valid training examples. Student proposals are
    counterfactual when the teacher owns execution; preference is not inferred.
    """
    def __init__(self, output, *, episode_id, fit_episodes, source_sha256):
        if episode_id not in set(fit_episodes): raise ValueError('Fit episode required')
        self.output=Path(output);self.output.mkdir(parents=True,exist_ok=False)
        self.episode_id=episode_id;self.source_sha256=source_sha256
        self.pending=None;self.step=0

    def begin(self, *, image, state, student, teacher, owner, reason, memory_before,
              memory_after, observation_id, student_observation_id, teacher_observation_id,
              noise_seed, handback=False, proposal_draw_index=0):
        if self.pending is not None: raise ValueError('Unacknowledged execution')
        if observation_id != student_observation_id or observation_id != teacher_observation_id:
            raise ValueError('Candidates must share the same observation')
        if owner not in ('student','teacher'): raise ValueError('Unknown execution owner')
        student=np.asarray(student,dtype=np.float32);teacher=np.asarray(teacher,dtype=np.float32)
        if student.shape!=(7,) or teacher.shape!=(7,) or not np.isfinite([student,teacher]).all():
            raise ValueError('Finite seven-dimensional commands required')
        if np.max(np.abs([student,teacher]))>1: raise ValueError('Store applied-unit clipped commands')
        if owner=='teacher' and not reason: raise ValueError('Teacher takeover reason required')
        row=dict(schema_version=1,episode_id=self.episode_id,step=self.step,observation_id=observation_id,
                 image_sha256=array_digest(image),state_sha256=array_digest(state),
                 student_action=student.tolist(),teacher_action=teacher.tolist(),executed_owner=owner,
                 student_executed=owner=='student',teacher_executed=owner=='teacher',
                 preference_label='teacher_designated' if owner=='teacher' else 'none',
                 observed_student_failure=False,intervention_reason=reason,handback=bool(handback),
                 teacher_memory_before=memory_before,teacher_memory_after=memory_after,
                 source_sha256=self.source_sha256,noise_seed=int(noise_seed),proposal_draw_index=int(proposal_draw_index))
        path=self.output/f'step_{self.step:04d}_intent.json'
        with path.open('x') as f:json.dump(row,f,indent=2,allow_nan=False)
        self.pending=row
        return (student if owner=='student' else teacher).copy()

    def acknowledge(self, *, applied, post_state, success):
        if self.pending is None: raise ValueError('No pending execution')
        row=dict(self.pending);expected=np.asarray(row[row['executed_owner']+'_action'],dtype=np.float32)
        if not np.array_equal(np.asarray(applied,dtype=np.float32),expected):
            raise ValueError('Execution differs from recorded intent')
        row.update(post_state_sha256=array_digest(post_state),native_success_after=bool(success),status='executed')
        with (self.output/f'step_{self.step:04d}_executed.json').open('x') as f:
            json.dump(row,f,indent=2,allow_nan=False)
        self.pending=None;self.step+=1
        return row


def takeover_reason(history, *, minimum_step=40, window=20, improvement=.005):
    """Prospective heuristic; never labels the unexecuted student command wrong."""
    if len(history)<minimum_step or history[-1]['success']:return None
    if len(history)>=4 and all(r['grasp'] for r in history[-4:-1]) and not history[-1]['grasp']:
        return 'lost_stable_grasp'
    recent=history[-window:]
    if len(recent)==window and len({r['grasp'] for r in recent})==1:
        if recent[0]['distance']-min(r['distance'] for r in recent)<improvement:
            return 'stagnation_heuristic'
    return None
