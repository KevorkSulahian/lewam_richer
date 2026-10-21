from types import SimpleNamespace
import numpy as np
import pytest
pytest.importorskip('scipy')
from scipy.spatial.transform import Rotation
from scripts.rich.validate_recovery_expert import tracking_action


def settings(origin=None):
    return SimpleNamespace(input_min=-np.ones(6), input_max=np.ones(6),
        output_max=np.array([.05]*3+[.5]*3), output_min=-np.array([.05]*3+[.5]*3),
        input_ref_frame='world' if origin is None else 'base', origin_ori=origin)


def test_feedback_reaches_same_world_target_in_rotated_controller_frame():
    target = np.array([.01, -.005, .02]); current = np.zeros(3)
    for origin in [np.eye(3), Rotation.from_euler('z', 90, degrees=True).as_matrix()]:
        ctrl = settings(origin)
        action = tracking_action(np.zeros(7), target, np.eye(3), current, np.eye(3), ctrl)
        np.testing.assert_allclose(current+origin@(action[:3]*ctrl.output_max[:3]), target)


def test_orientation_feedback_composes_reference_and_feedforward_and_keeps_gripper():
    ctrl = settings(); raw = np.array([0, 0, 0, 0, 0, .2, -1.])
    reference = Rotation.from_euler('z', .1).as_matrix()
    action = tracking_action(raw, np.zeros(3), reference, np.zeros(3), np.eye(3), ctrl)
    np.testing.assert_allclose(Rotation.from_rotvec(action[3:6]*ctrl.output_max[3:]).as_matrix(),
                               Rotation.from_euler('z', .2).as_matrix(), atol=1e-12)
    assert action[6] == -1


def test_teacher_output_stays_within_native_action_bounds_for_large_errors():
    action = tracking_action(np.ones(7), np.ones(3), np.eye(3), np.zeros(3), np.eye(3), settings())
    assert np.isfinite(action).all() and np.max(np.abs(action)) <= 1
