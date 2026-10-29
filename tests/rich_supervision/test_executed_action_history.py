import numpy as np
import pytest

from lewam.rich_supervision.executed_action_history import (
    ExecutedActionHistory, recorded_action_history,
)


def test_training_online_alignment_stride_reset_and_unexecuted_suffix():
    actions = np.arange(30, dtype=np.float32).reshape(10, 3)
    mean, std = [1, 2, 3], [2, 4, 5]
    tracker = ExecutedActionHistory(mean, std, 3, 2)
    tracker.reset('a'); tracker.reset('b')
    for step in range(10):
        actual = tracker.at_observation('a', step)
        reference = recorded_action_history(actions, step, mean, std, 3, 2)
        for left, right in zip(actual, reference):
            np.testing.assert_array_equal(left, right)
        # A future command may be arbitrary: neither the online nor training
        # path is permitted to inspect it, even for validation.
        poisoned = actions.copy(); poisoned[step:] = np.nan
        for left, right in zip(actual, recorded_action_history(poisoned, step, mean, std, 3, 2)):
            np.testing.assert_array_equal(left, right)
        for i in range(3):
            source = step-(2-i)*2-1
            assert actual[1][i] == (source >= 0)
            if source >= 0:
                np.testing.assert_allclose(actual[0][i], (actions[source]-mean)/std, rtol=1e-7)
        tracker.record_executed('a', step, actions[step])
    assert not tracker.at_observation('b', 0)[1].any()
    tracker.reset('a')
    assert not tracker.at_observation('a', 0)[1].any()


def test_reject_queued_chunks_duplicate_commands_and_future_observations():
    tracker = ExecutedActionHistory([0, 0], [1, 1], 2)
    with pytest.raises(ValueError): tracker.at_observation(0, 0)
    tracker.reset(0)
    with pytest.raises(ValueError): tracker.record_executed(0, 0, np.ones((5, 2)))
    with pytest.raises(ValueError): tracker.at_observation(0, 1)
    tracker.record_executed(0, 0, [0.2, -0.4])
    with pytest.raises(ValueError): tracker.record_executed(0, 0, [1, 1])
    with pytest.raises(ValueError): tracker.record_executed(0, 2, [1, 1])
    values, valid = tracker.at_observation(0, 1)
    values[:] = 99
    assert tracker.at_observation(0, 1)[0][-1, 0] != 99
    assert valid.tolist() == [False, True]


@pytest.mark.parametrize('std', [[0], [-1], [float('nan')]])
def test_invalid_normalization_is_rejected(std):
    with pytest.raises(ValueError): ExecutedActionHistory([0], std, 2)
