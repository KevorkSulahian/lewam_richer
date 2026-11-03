import json

import numpy as np
import pytest

from lewam.rich_supervision.toolhang_generality import (
    qualification_plan,
    source_gate,
    validate_source_trace,
)


def contract():
    return dict(initializations=2, takeover_actions=[80, 120], flow_seeds=[70007, 170007])


def test_plan_covers_every_unfinished_state_with_both_sources():
    expected = {("train_000", 80, 70007), ("train_000", 120, 170007),
                ("train_001", 80, 70007), ("train_001", 120, 170007)}
    rows = qualification_plan(contract(), expected)
    assert len(rows) == 8
    assert {(r["episode_id"], r["takeover"], r["flow_seed"], r["source"]) for r in rows} == {
        (*key, source) for key in expected for source in ("reset", "progress")}


def test_plan_skips_completed_prefixes_and_rejects_unknown_cases():
    subset = {("train_000", 80, 70007)}
    assert len(qualification_plan(contract(), subset)) == 2
    with pytest.raises(ValueError, match="inventory"):
        qualification_plan(contract(), set())
    with pytest.raises(ValueError, match="inventory"):
        qualification_plan(contract(), {("train_999", 80, 70007)})


def pair(episode="train_000", reset=True, progress=True):
    return [dict(episode_id=episode, takeover=80, flow_seed=70007, source="reset",
                 native_success=reset, start_state_sha256="same"),
            dict(episode_id=episode, takeover=80, flow_seed=70007, source="progress",
                 native_success=progress, start_state_sha256="same")]


def test_gate_requires_four_distinct_joint_initializations():
    records = sum((pair(f"train_{i:03d}") for i in range(4)), [])
    result = source_gate(records, 8)
    assert result["passed"] and result["joint_success_initialization_count"] == 4
    assert result["counts"]["joint"] == 4


def test_gate_does_not_count_multiple_cases_from_one_initialization():
    records = pair() + [dict(r, takeover=120, flow_seed=170007) for r in pair()]
    result = source_gate(records, 8)
    assert not result["passed"]
    assert result["joint_success_initialization_count"] == 1


def test_gate_retains_source_only_and_joint_failures():
    records = pair(reset=True, progress=False) + pair("train_001", False, True) + pair("train_002", False, False)
    result = source_gate(records, 8)
    assert result["counts"]["reset_only"] == 1
    assert result["counts"]["progress_only"] == 1
    assert result["counts"]["both_failed"] == 1


def test_gate_rejects_mismatched_paired_states():
    records = pair()
    records[1]["start_state_sha256"] = "different"
    with pytest.raises(ValueError, match="states differ"):
        source_gate(records, 8)


def valid_trace():
    states = np.zeros((4, 3)); states[:, 0] = np.arange(4) * .05
    return dict(states=states, start_state=states[0], actions=np.zeros((4, 7)),
                rgb=np.zeros((4, 224, 224, 3), dtype=np.uint8),
                native_success=np.ones(4, dtype=bool), source=np.zeros(4, dtype=bool))


def test_trace_validation_accepts_aligned_persistent_success():
    assert validate_source_trace(valid_trace())


def test_trace_validation_rejects_action_image_misalignment():
    trace = valid_trace(); trace["rgb"] = trace["rgb"][:-1]
    with pytest.raises(ValueError, match="lengths differ"):
        validate_source_trace(trace)


def test_trace_validation_requires_sustained_success():
    trace = valid_trace(); trace["native_success"][-1] = False
    assert not validate_source_trace(trace)
