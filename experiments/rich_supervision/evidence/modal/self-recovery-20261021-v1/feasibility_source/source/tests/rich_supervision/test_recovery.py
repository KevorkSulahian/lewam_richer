import numpy as np
import pytest
from lewam.rich_supervision.recovery import failure_category, require_training_episode, expert_gate


def test_failure_stages_do_not_mistake_ever_assembly_for_completion():
    flags = np.zeros((3, 4), bool)
    assert failure_category(flags, False) == 'never_frame_grasp'
    flags[0, 0] = True
    assert failure_category(flags, False) == 'frame_not_inserted'
    flags[1, 2] = True
    assert failure_category(flags, False) == 'assembly_lost'
    flags[-1, 2] = True
    assert failure_category(flags, False) == 'never_tool_grasp'
    flags[1, 1] = True
    assert failure_category(flags, False) == 'hanging_incomplete'
    assert failure_category(flags, True) == 'success'


def test_recovery_training_rejects_both_heldout_partitions():
    split = {'partitions': {'train': ['a'], 'validation': ['b'], 'test': ['c']},
             'episodes': [{'episode_id': x} for x in 'abc']}
    assert require_training_episode(split, 'a') == {'episode_id': 'a'}
    for key in ['b', 'c', 'missing']:
        with pytest.raises(ValueError, match='training episodes only'):
            require_training_episode(split, key)


def test_expert_gate_needs_distinct_valid_successful_corrections_and_controls():
    def row(key, **kw):
        return dict(episode_id=key, perturbed=True, native_success=True, finite_actions=True,
                    max_action_absolute=.5, control_success=True, disturbance_eef_displacement_m=.01,
                    success_before_correction=False, persistent_success=True, **kw)
    records = [row('a')] * 20
    assert not expert_gate(records)['passed']
    records += [row(x) for x in 'bcd']
    assert expert_gate(records)['passed']
    for name, value in [('perturbed', False), ('finite_actions', False), ('native_success', False),
                        ('control_success', False), ('max_action_absolute', 1.1),
                        ('disturbance_eef_displacement_m', .001), ('success_before_correction', True),
                        ('persistent_success', False)]:
        changed = [dict(r, **{name: value}) for r in records]
        assert not expert_gate(changed)['passed']


def test_object_retargeting_preserves_relative_pose_under_changed_reference():
    from scripts.rich.validate_recovery_expert import pose, object_target
    demo_reference = pose([1, 2, 3], np.eye(3)); demo_target = pose([1.1, 2, 3], np.eye(3))
    rotation = np.array([[0, -1, 0], [1, 0, 0], [0, 0, 1]])
    actual_reference = pose([4, 5, 6], rotation)
    target = object_target(actual_reference, demo_reference, demo_target)
    np.testing.assert_allclose(np.linalg.inv(actual_reference)@target,
                               np.linalg.inv(demo_reference)@demo_target)
    np.testing.assert_allclose(target[:3, 3], [4, 5.1, 6])


def test_release_checks_placement_pose_without_requiring_post_release_assembly():
    from scripts.rich.validate_recovery_expert import pose, placement_ready
    reference = pose([0, 0, 1], np.eye(3))
    assert placement_ready(pose([.005, 0, 1], np.eye(3)), reference)
    assert not placement_ready(pose([.02, 0, 1], np.eye(3)), reference)
    assert not placement_ready(pose([0, 0, 1], np.diag([-1, -1, 1])), reference)
