import numpy as np
import pytest
import torch

from weight_space_repair.offline_specificity import (
    BUDGETS,
    _cluster_bootstrap,
    _coordinates,
    _proposal,
    _rel,
)
from weight_space_repair.proposals import EditBudget


def test_relative_difference_is_per_row():
    reference = torch.tensor([[[3.0, 4.0]], [[0.0, 2.0]]])
    other = reference + torch.tensor([[[0.0, 0.0]], [[0.0, 1.0]]])
    assert _rel(reference, other).tolist() == pytest.approx([0.0, 0.5])


def test_flat_coordinates_map_to_valid_tensor_indices():
    parameters = {"a": torch.zeros(2, 3), "action_out.1.bias": torch.zeros(4)}
    grouped = _coordinates(parameters, np.array([0, 5, 6, 9]), np.array([1, -1, 1, -1]), 0.01, ["a", "action_out.1.bias"])
    assert grouped == {"a": [((0, 0), 0.01), ((1, 2), -0.01)], "action_out.1.bias": [((0,), 0.01), ((3,), -0.01)]}
    proposal = _proposal("t", {"action_out.1.bias": grouped["action_out.1.bias"]}, "note")
    assert proposal.edits[0].indices == ((0,), (3,))


def test_budget_levels_are_ordered():
    assert BUDGETS["small"].max_abs_delta < BUDGETS["wide"].max_abs_delta
    assert isinstance(BUDGETS["small"], EditBudget)


def test_cluster_bootstrap_resamples_cases_not_observations():
    values = np.array([1.0, 1.0, 3.0, 3.0])
    cases = np.array([0, 0, 1, 1])
    interval = _cluster_bootstrap(values, cases, np.zeros(2), np.array([5, 6]), seed=1, replicates=200)
    assert interval[0] <= 2.0 <= interval[1] and interval[0] >= 1.0 and interval[1] <= 3.0
