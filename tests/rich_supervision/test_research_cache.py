from pathlib import Path

import numpy as np
import pytest

from lewam.rich_supervision.research_cache import (
    FEATURE_DEFINITIONS, evenly_spaced_starts, prepare_contract, previous_rows, stage_index, verify_contract,
)

ROOT = Path(__file__).resolve().parents[2]


def test_full_contract_covers_train_and_all_successful_corrections():
    contract = prepare_contract(ROOT)
    verify_contract(contract, ROOT, mode='full')
    assert len(contract['windows']) == 3720
    assert len(contract['corrections']) == 190
    assert sum(not row['joint_success'] for row in contract['corrections'].values()) == 59
    assert {row['episode_id'] for row in contract['windows']} == set(sum(contract['split']['partitions'].values(), []))
    assert contract['simulator_actions'] == contract['policy_optimizer_updates'] == 0
    assert set(FEATURE_DEFINITIONS) >= {'trunk_mean', 'trunk_grid_2x2', 'keypoint_maps', 'preprojector',
                                       'latent', 'transformer_3', 'privileged_state'}


def test_window_and_persistence_rules_are_causal():
    assert evenly_spaced_starts(17) == list(range(12))
    assert evenly_spaced_starts(127)[-1] == 121
    targets = np.asarray([[1., 2.], [3., 4.], [5., 6.]])
    np.testing.assert_array_equal(previous_rows(targets, np.asarray([0, 1, 2])),
                                  np.asarray([[0., 0.], [1., 2.], [3., 4.]]))
    with pytest.raises(ValueError):
        previous_rows(targets, np.asarray([1, 2, 3]))


def test_stage_is_exclusive_and_success_takes_precedence():
    assert stage_index(grasp=False, raised=False, on_peg=False) == 0
    assert stage_index(grasp=True, raised=False, on_peg=False) == 1
    assert stage_index(grasp=True, raised=True, on_peg=False) == 2
    assert stage_index(grasp=False, raised=True, on_peg=True) == 3
