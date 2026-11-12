"""Experimental placement guards; synthetic-tested, not native-qualified.

Engineering defaults are hypotheses, not paper thresholds. Historical oracle
code stays unchanged. A fallback always uses the current policy command.
"""
from dataclasses import dataclass
import numpy as np
from .placement_oracle import PlacementOracle, ready
from lewam.rich_supervision.square_corrections import scene, pose, pose_error


@dataclass(frozen=True)
class GuardConfig:
    window: int = 20
    maximum_height_range_m: float = .005
    maximum_xy_range_m: float = .005
    minimum_remaining_actions: int = 60
    maximum_alignment_actions: int = 28
    maximum_teacher_actions: int = 60

    def __post_init__(self):
        if (self.window < 20 or self.maximum_height_range_m <= 0
                or self.maximum_xy_range_m <= 0
                or self.minimum_remaining_actions < self.maximum_teacher_actions
                or not 1 <= self.maximum_alignment_actions <= self.maximum_teacher_actions):
            raise ValueError('invalid placement guard configuration')


def trigger_evidence(samples, *, remaining_actions, config=GuardConfig()):
    """Only completed, pre-action samples may be supplied by the caller."""
    enough = len(samples) >= config.window
    window = samples[-config.window:]
    finite = enough and all(np.isfinite(s[k]) for s in window for k in ['height', 'peg_xy'])
    height_range = float(np.ptp([s['height'] for s in window])) if finite else None
    xy_range = float(np.ptp([s['peg_xy'] for s in window])) if finite else None
    checks = dict(history=enough, finite=bool(finite),
                  legacy_eligible=bool(finite and ready(window)),
                  opportunity=remaining_actions >= config.minimum_remaining_actions,
                  height_stationary=bool(finite and height_range <= config.maximum_height_range_m),
                  xy_stationary=bool(finite and xy_range <= config.maximum_xy_range_m))
    return dict(eligible=all(checks.values()), checks=checks,
                height_range_m=height_range, xy_range_m=xy_range,
                remaining_actions=remaining_actions)


class GuardedPlacementOracle:
    """Single takeover: terminate permanently on grasp loss or exhausted budget.

    Pass a fresh ordinary-policy action every step, including during takeover.
    This wrapper is not used by archived runners. After termination it cannot
    rearm. A future runner must enforce one instance per episode.
    """
    def __init__(self, task, *, config=GuardConfig(), safeguards=True):
        self.config = config
        self.safeguards = safeguards
        self.teacher = PlacementOracle(task)
        self.stop_reason = None
        self.previous_eef = None

    def action(self, task, policy_command):
        raw = np.asarray(policy_command, dtype=np.float32)
        if raw.shape != (7,) or not np.isfinite(raw).all():
            raise ValueError('current policy command must be finite with seven coordinates')
        fallback = np.clip(raw, -1, 1)
        s = scene(task)
        teacher = self.teacher
        desired = pose(s['peg'][:3, 3] + s['peg'][:3, :3] @ np.array([0., 0., .065]), teacher.rotation)
        distance, angle = pose_error(desired, s['nut'])
        horizontal = float(np.linalg.norm((s['peg'][:3, :3].T @ (s['nut'][:3, 3] - s['peg'][:3, 3]))[:2]))
        finite = bool(np.isfinite([distance, angle, horizontal]).all())
        checks = dict(horizontal=horizontal < .012, angle=angle < .15,
                      distance_or_ticks=distance < .012 or teacher.phase_ticks + 1 >= 28)
        observed = None if self.previous_eef is None else (s['eef'][:3, 3] - self.previous_eef).tolist()
        self.previous_eef = s['eef'][:3, 3].copy()
        detail = dict(pre_action_phase=teacher.phase, pre_action_grasp=bool(s['grasp']),
                      horizontal_m=horizontal, pose_distance_m=float(distance), angle_rad=float(angle),
                      release_checks=checks, observed_eef_delta_m=observed)
        if self.stop_reason is None:
            if not finite:
                self.stop_reason = 'nonfinite_geometry'
            elif teacher.ticks >= self.config.maximum_teacher_actions:
                self.stop_reason = 'teacher_budget'
            elif self.safeguards and teacher.phase == 'align_lower' and not s['grasp']:
                self.stop_reason = 'grasp_lost_during_alignment'
            elif self.safeguards and teacher.phase == 'align_lower' and teacher.phase_ticks >= self.config.maximum_alignment_actions:
                self.stop_reason = 'alignment_budget'
        if self.stop_reason is not None:
            detail.update(phase='policy', stop_reason=self.stop_reason,
                          teacher_actions=teacher.ticks, command=fallback.tolist())
            return fallback, detail
        command, log = teacher.action(task)
        detail.update(log, stop_reason=None, next_phase=teacher.phase,
                      teacher_actions=teacher.ticks, command=np.asarray(command).tolist())
        return command, detail
