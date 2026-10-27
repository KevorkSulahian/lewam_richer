import numpy as np
import pytest

from lewam.rich_supervision.corrected_labels import fit_development_rows, population_masks, require_identical_features


def split():
    return {'partitions': {'fit': ['a'], 'development': ['b'], 'audit': ['c']}}


def test_audit_is_rejected_before_relabeling():
    episodes = np.array(['a', 'b', 'c'])
    with pytest.raises(ValueError, match='Audit'):
        fit_development_rows(episodes, split())
    np.testing.assert_array_equal(fit_development_rows(episodes[:2], split()), [True, True])


def test_corrective_prefix_and_takeover_are_exclusive():
    corrections = {'case': {'takeover_step': 4}}
    masks = population_masks(np.array(['ordinary', 'corrective', 'corrective', 'corrective']),
        np.array(['a', 'case', 'case', 'case']), np.array([0, 0, 3, 4]), corrections)
    np.testing.assert_array_equal(masks['ordinary'], [True, False, False, False])
    np.testing.assert_array_equal(masks['corrective_prefix'], [False, True, True, False])
    np.testing.assert_array_equal(masks['post_takeover'], [False, False, False, True])


def test_feature_bytes_must_match_exactly():
    first = {'x': np.array([1., np.nan], dtype=np.float32)}
    second = {'x': np.array([1., np.nan], dtype=np.float32)}
    require_identical_features(first, second, ['x'])
    second['x'].view(np.uint32)[0] += 1
    with pytest.raises(ValueError, match='Feature bytes'):
        require_identical_features(first, second, ['x'])
