import numpy as np
import pytest

from lewam.rich_supervision.action_history import delayed_actions, mean_row_errors, perturb_actions, residual_prediction


def test_delays_use_causal_trace_and_zero_initial_history():
    actions = np.arange(30, dtype=float).reshape(6, 5)
    steps = np.array([0, 1, 2, 3, 4, 5])
    np.testing.assert_array_equal(delayed_actions(actions, steps, 2),
        [[0]*5, [0]*5, actions[0], actions[1], actions[2], actions[3]])
    np.testing.assert_array_equal(delayed_actions(actions, steps, 4),
        [[0]*5]*4+[actions[0], actions[1]])


def test_perturbations_are_seed_reproducible_and_clipped():
    actions = np.full((100, 2), .99)
    first, receipt = perturb_actions(actions, np.ones(2), 3, .5)
    second, _ = perturb_actions(actions, np.ones(2), 3, .5)
    np.testing.assert_array_equal(first, second)
    assert first.min() >= -1 and first.max() <= 1
    assert 0 <= receipt['action_clip_rate'] <= 1
    assert 0 <= receipt['noise_clip_rate'] <= 1


def test_residual_adds_supplied_not_clean_history():
    model = dict(kind='ridge', xm=np.zeros(1), xs=np.ones(1), ym=np.zeros(1), ys=np.ones(1),
                 weights=np.ones((1, 1)), bias=np.zeros(1))
    supplied = np.array([[2.], [3.]])
    np.testing.assert_array_equal(residual_prediction(model, supplied), np.array([[4.], [6.]]))


def test_repeated_draws_average_within_rows_before_grouping():
    targets = np.zeros((1, 1))
    valid = np.ones((1, 1), dtype=bool)
    draws = np.array([[[1.]], [[3.]]])
    np.testing.assert_array_equal(mean_row_errors(draws, targets, valid, np.ones(1)), [[5.]])


def test_delay_rejects_steps_beyond_trace():
    with pytest.raises(ValueError):
        delayed_actions(np.zeros((2, 1)), np.array([0, 5]), 2)
