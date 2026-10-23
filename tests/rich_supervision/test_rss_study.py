import pytest
from lewam.rich_supervision.rss_study import (new_budget, reserve, diagnostic_gate,
    paired_source_gate, resource_bound, choose_duration)


def test_reservations_fail_closed_without_mutating_input():
    b = new_budget()
    a = reserve(b, "diagnostic-v1", "diagnostics", 4)
    assert not b["entries"]
    with pytest.raises(ValueError): reserve(a, "diagnostic-v1", "diagnostics", 4)
    with pytest.raises(ValueError): reserve(a, "too-large", "diagnostics", 27)
    with pytest.raises(ValueError): reserve(a, "nan", "diagnostics", float("nan"))
    assert resource_bound(1800, gpu=True) < 3


def test_incomplete_diagnostics_never_unlock_collection():
    assert not diagnostic_gate({})["passed"]
    receipt = {"checks": dict.fromkeys(("source_identity", "train_only", "sample_alignment",
        "routing", "native_parity", "finite_gradients", "parameter_updates", "tiny_memorization"), True)}
    assert diagnostic_gate(receipt)["passed"]
    receipt["checks"]["tiny_memorization"] = False
    assert diagnostic_gate(receipt)["failed_or_missing"] == ["tiny_memorization"]


def test_source_requires_diversity_pairs_and_train_provenance():
    rows = [dict(takeover_id=str(i), episode_id=str(i % 20), partition="train",
        reset_success=True, progress_success=True, restoration_verified=True) for i in range(30)]
    assert paired_source_gate(rows)["passed"]
    rows[-1]["progress_success"] = False
    assert not paired_source_gate(rows)["passed"]
    rows[-1]["partition"] = "validation"
    with pytest.raises(ValueError): paired_source_gate(rows)
    with pytest.raises(ValueError): paired_source_gate(rows[:1] * 2)


def test_common_checkpoint_rule_and_tie():
    scores = {p: dict.fromkeys("ABCD", .8) for p in (2, 5, 10)}
    assert choose_duration(scores) == 2
    scores[5]["B"] = .9
    assert choose_duration(scores) == 5
    del scores[10]["A"]
    with pytest.raises(ValueError): choose_duration(scores)
