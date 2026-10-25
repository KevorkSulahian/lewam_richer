import numpy as np
import pytest

from lewam.rich_supervision.rss_mechanism import (
    action_rms_differences, assert_train_records, episode_partition,
    evenly_spaced_starts, first_sustained_divergence, fit_masked_ridge,
    gradient_comparison, learnability_gate, masked_action_mse, mean_baseline,
    outcome_group, persistence_baseline, phase_scores, ridge_predict,
)


def test_episode_partition_is_deterministic_and_grouped():
    episodes = [f"demo_{i}" for i in range(93)]
    result = episode_partition(episodes)
    assert result == episode_partition(episodes)
    assert [len(result[k]) for k in ("fit", "development", "audit")] == [65, 14, 14]
    assert len({e for values in result.values() for e in values}) == 93
    with pytest.raises(ValueError):
        episode_partition(episodes + ["demo_0"])


def test_corrective_scope_and_window_selection():
    records = [dict(takeover_id="demo_0_t80_s1", episode_id="demo_0", partition="train")]
    assert_train_records(records)
    with pytest.raises(ValueError):
        assert_train_records([dict(takeover_id="x", episode_id="confirmation_0", partition="confirmation")])
    with pytest.raises(ValueError):
        assert_train_records(records * 2)
    assert np.array_equal(evenly_spaced_starts([9, 1, 5], 2), [1, 9])
    with pytest.raises(ValueError):
        evenly_spaced_starts([1, 1])


def test_first_sustained_divergence_and_unequal_lengths():
    left = np.zeros((8, 7))
    right = left.copy()
    right[2:7, 0] = .2
    assert np.isclose(action_rms_differences(left, right)[2], .2 / np.sqrt(7))
    assert first_sustained_divergence(left, right, threshold=.01) == 0
    assert first_sustained_divergence(left, right[:3], threshold=.01) is None
    assert first_sustained_divergence(left, right, threshold=1) is None


def test_outcome_groups_keep_gains_and_losses_distinct():
    assert outcome_group(True, False) == "frozen_only"
    assert outcome_group(False, True) == "candidate_only"
    assert outcome_group(True, True) == "both_success"
    assert outcome_group(False, False) == "both_fail"


def test_masked_metrics_and_baselines_ignore_invalid_actions():
    target = np.ones((2, 10, 7))
    mask = np.ones((2, 10), bool)
    mask[:, -1] = False
    prediction = np.zeros_like(target)
    assert masked_action_mse(prediction, target, mask) == 1
    assert mean_baseline(target[:1], mask[:1], target[1:], mask[1:]) == 0
    previous = np.zeros((1, 7))
    assert persistence_baseline(previous, target[1:], mask[1:]) == 1


def test_masked_ridge_learns_cross_episode_mapping():
    x = np.arange(80, dtype=float).reshape(10, 8) / 80
    target = np.repeat(x[:, None, :7], 10, axis=1)
    mask = np.ones((10, 10), bool)
    model = fit_masked_ridge(x, target, mask, 1e-6)
    prediction = ridge_predict(model, x)
    assert masked_action_mse(prediction, target, mask) < 1e-10


def test_phase_scores_and_gradient_conflict():
    result = phase_scores(["carry", "carry", "release"], ["carry", "release", "release"], ("carry", "release"))
    assert result["accuracy"] == pytest.approx(2 / 3)
    assert 0 < result["macro_f1"] < 1
    gradients = gradient_comparison({"encoder": np.array([1., 0.])}, {"encoder": np.array([-2., 0.])})
    assert gradients["encoder"]["opposing"]
    assert gradients["encoder"]["cosine"] == -1
    assert gradients["encoder"]["corrective_ordinary_ratio"] == 2


def test_learnability_gate_requires_prospective_reduction():
    assert learnability_gate(.8, 1)["passed"]
    assert not learnability_gate(.9, 1)["passed"]
    assert learnability_gate(.8, 1)["relative_reduction"] == pytest.approx(.2)
    with pytest.raises(ValueError):
        learnability_gate(1, 0)
