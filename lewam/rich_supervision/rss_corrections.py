"""Progress-aware initialization of the already qualified Square controller.

This changes collection behavior only. No privileged signal enters the policy.
The original controller and old correction data remain untouched.
"""
import numpy as np
from .square_corrections import Corrector, scene


def initial_phase(*, grasp_history, nut_height, settled_height, centered, level,
                  seated_height, native_success):
    if not np.isfinite([nut_height, settled_height]).all():
        raise ValueError('Finite physical heights required')
    stable = len(grasp_history) >= 3 and all(grasp_history[-3:])
    if centered and level and seated_height:
        return 'release'
    if stable:
        return 'carry' if nut_height-settled_height >= .10 else 'secure_lift'
    if native_success:
        return 'retreat'
    return 'open_raise'


class ProgressCorrector(Corrector):
    def __init__(self, reference, task, grasp_history, settled_height):
        super().__init__(reference)
        s = scene(task)
        relative = s['peg'][:3,:3].T @ (s['nut'][:3,3]-s['peg'][:3,3])
        # Axis alignment is invariant to the four reachable square yaw choices.
        upright = float(s['nut'][:3,2] @ s['peg'][:3,2]) > np.cos(.15)
        self.phase = initial_phase(grasp_history=grasp_history,
            nut_height=float(s['nut'][2,3]), settled_height=settled_height,
            centered=float(np.linalg.norm(relative[:2])) < .012,
            level=upright, seated_height=float(s['nut'][2,3]) < task.table_offset[2]+.05,
            native_success=s['success'])
        self.pickup_height = settled_height
        self.grasp_streak = min(len(grasp_history), 3) if all(grasp_history[-3:]) else 0
        self.initial_phase = self.phase
        self.initial_grasp = s['grasp']


def progress_summary(telemetry, takeover):
    """Local continuation quality, independent of eventual source success."""
    if takeover < 3 or takeover >= len(telemetry):
        raise ValueError('Need a history and continuation')
    initial = all(r['native_grasp'] for r in telemetry[takeover-3:takeover])
    first = telemetry[takeover:takeover+20]
    lost = initial and any(not r['native_grasp'] and not r['native_success'] for r in first)
    return dict(stable_grasp_at_takeover=initial, grasp_lost_before_success_within_20=bool(lost),
                continuation_actions=len(telemetry)-takeover)
