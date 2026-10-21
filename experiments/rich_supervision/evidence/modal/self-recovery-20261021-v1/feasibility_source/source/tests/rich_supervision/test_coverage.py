import numpy as np
from lewam.rich_supervision.coverage import episode_seed, persistence, selected_steps, supported_channels


def test_persistence_never_crosses_episode_or_invents_future():
    flags = np.ones((5, 4))
    np.testing.assert_array_equal(persistence(flags), [1, 1, 1, 0, 0])
    flags[2, 3] = 0
    np.testing.assert_array_equal(persistence(flags), np.zeros(5))


def test_training_selection_covers_endings_and_rare_positive_and_is_unique():
    flags = np.zeros((500, 5))
    flags[317, 3] = 1
    chosen = selected_steps(flags, True)
    assert 317 in chosen and 0 in chosen and set(range(474, 498)) <= set(chosen)
    assert np.all(np.diff(chosen) > 0) and chosen[-1] == 497


def test_validation_selection_does_not_depend_on_targets():
    np.testing.assert_array_equal(selected_steps(np.zeros((500, 5)), False),
                                  selected_steps(np.ones((500, 5)), False))


def test_support_requires_diverse_demonstrations_not_just_repeated_rows():
    values = np.zeros((100, 5)); values[:25] = 1
    ids = np.asarray(['a']*100)
    assert not any(supported_channels(values, ids)[0])
    ids = np.asarray([str(i % 5) for i in range(100)])
    assert all(supported_channels(values, ids)[0])


def test_noise_identity_is_independent_of_batch_order_or_stopping():
    seeds = {key: episode_seed(key, 70007, 23) for key in ('ep_a', 'ep_b', 'ep_c')}
    assert seeds['ep_c'] == episode_seed('ep_c', 70007, 23)
    assert len(set(seeds.values())) == 3
    assert episode_seed('ep_c', 170007, 23) != seeds['ep_c']
    assert episode_seed('ep_c', 70007, 24) != seeds['ep_c']
