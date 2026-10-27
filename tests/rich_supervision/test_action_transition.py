import numpy as np
from lewam.rich_supervision.research_cache import causal_target_labels
from scripts.rich.action_transition_analysis import temporal_group


def test_physical_targets_use_current_not_previous_scene():
    seen=[]
    def scene(t):
        seen.append(t)
        return np.full(12,t),t>=5,t>=6,t>=7
    labels=causal_target_labels(6,scene)
    assert seen==[5,6]
    np.testing.assert_array_equal(labels['geometry'],np.full(12,6))
    np.testing.assert_array_equal(labels['previous_geometry'],np.full(12,5))
    assert labels['stage']==2
    first=causal_target_labels(0,scene)
    np.testing.assert_array_equal(first['geometry'],first['previous_geometry'])


def test_takeover_cut_is_exact_and_onset_is_inclusive():
    assert temporal_group(79,80)=='prefix'
    assert temporal_group(80,80)=='onset_0_10'
    assert temporal_group(90,80)=='onset_0_10'
    assert temporal_group(91,80)=='continuation'
