"""Versioned release-aware takeover and state-based handback rules."""
from .paired_corrections import takeover_reason as original_reason


def takeover_reason(history):
    if not history:return None
    # An opening command after a recent grasp is a commanded release, not
    # evidence of accidental grasp loss. This grace also suppresses stagnation.
    recent_grasp=any(r['grasp'] for r in history[-20:])
    commanded_open=any(r['previous_grip']<0 for r in history[-3:])
    if recent_grasp and commanded_open:return None
    return original_reason(history)


def handback_ready(history, *, entry_grasp, entry_distance, teacher_steps):
    if teacher_steps<5 or len(history)<3:return False
    if not all(r['grasp'] for r in history[-3:]):return False
    current=history[-1]
    if current['height_above_settled']<.04:return False
    # Compare nut-to-peg distance only when both endpoints are grasped.
    return not entry_grasp or current['distance']<=entry_distance-.02


def collection_gate(outcomes):
    intervened=[r for r in outcomes if r['teacher_steps']>0]
    return (sum(r['teacher_steps'] for r in intervened)>=20 and len(intervened)>=2
            and all(r['handbacks']>0 and (r['student_steps_after_handback']>=5 or
                (r['success'] and r['student_steps_after_handback']>=1)) for r in intervened))
