import pytest

from weight_space_repair.saved_trajectory_diagnostic import (
    OUTCOME_GROUPS,
    outcome_group,
    select_exploratory_cases,
)


def row(index, frozen, candidate):
    return {"index": index, "frozen": {"success": frozen}, "candidate": {"success": candidate}}


def test_outcome_groups_are_explicit():
    assert outcome_group(row(0, False, True)) == OUTCOME_GROUPS[0]
    assert outcome_group(row(0, False, False)) == OUTCOME_GROUPS[1]
    assert outcome_group(row(0, True, False)) == OUTCOME_GROUPS[2]
    assert outcome_group(row(0, True, True)) == OUTCOME_GROUPS[3]


def test_selection_is_first_cases_per_group_in_stable_order():
    records = [
        row(9, True, True), row(7, False, False), row(8, False, True),
        row(3, True, False), row(2, True, True), row(4, False, False),
        row(1, False, True), row(5, True, False), row(6, True, True),
        row(10, False, True), row(11, False, False), row(12, True, False),
    ]
    selected = select_exploratory_cases(records, per_group=1)
    assert selected == [
        {"group": OUTCOME_GROUPS[0], "index": 1},
        {"group": OUTCOME_GROUPS[1], "index": 4},
        {"group": OUTCOME_GROUPS[2], "index": 3},
        {"group": OUTCOME_GROUPS[3], "index": 2},
    ]


def test_selection_rejects_missing_groups_and_duplicate_indices():
    records = [row(i, False, True) for i in range(3)]
    with pytest.raises(ValueError, match="not enough"):
        select_exploratory_cases(records, per_group=1)
    records.append(row(2, True, False))
    with pytest.raises(ValueError, match="unique indices"):
        select_exploratory_cases(records)
