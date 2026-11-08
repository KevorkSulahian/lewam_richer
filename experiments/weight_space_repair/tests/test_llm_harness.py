import json
import sys

import pytest

from weight_space_repair.llm_harness import build_prompt, extract_json, parse_codex_events, propose
from weight_space_repair.proposals import EditBudget

GOOD = {
    "schema_version": 1, "proposal_id": "p", "hypothesis": "h", "intended_effect": "e", "predicted_tradeoffs": "t",
    "diagnostic_justification": "j",
    "max_modification_budget": {"max_changed_parameters": 1, "max_abs_delta": 0.01, "max_l2_delta": 0.01},
    "edits": [{"parameter": "action_out.1.bias", "operation": "add", "indices": [[0]], "values": [0.001], "rationale": "r"}],
}
SHAPES = {"action_out.1.bias": [7]}


def test_arms_differ_only_by_diagnostics():
    plain = build_prompt("plain", EditBudget(), SHAPES, "fails early")
    diagnostic = build_prompt("diagnostic", EditBudget(), SHAPES, "fails early", "block 3 matters")
    assert "DIAGNOSTIC EVIDENCE" not in plain
    assert diagnostic.replace("DIAGNOSTIC EVIDENCE\nblock 3 matters\n\n", "") == plain
    with pytest.raises(ValueError):
        build_prompt("plain", EditBudget(), SHAPES, "x", "leak")
    with pytest.raises(ValueError):
        build_prompt("diagnostic", EditBudget(), SHAPES, "x")


def test_extract_json_handles_fences_and_prose():
    assert extract_json("sure {not json} ```json\n" + json.dumps(GOOD) + "\n``` done") == GOOD
    with pytest.raises(ValueError):
        extract_json("no object here")


def _events(text, extra=()):
    rows = [{"type": "thread.started", "thread_id": "t"}, {"type": "turn.started"}, *extra,
            {"type": "item.completed", "item": {"id": "i", "type": "agent_message", "text": text}},
            {"type": "turn.completed", "usage": {"input_tokens": 3, "output_tokens": 2}}]
    return "\n".join(json.dumps(row) for row in rows)


def _fake(tmp_path, payload, extra=()):
    script = tmp_path / "fake.py"
    script.write_text(f"import sys; sys.stdin.read(); print({_events(payload, extra)!r})")
    return (sys.executable, str(script))


def test_valid_and_invalid_attempts_are_both_logged(tmp_path):
    log = tmp_path / "log.jsonl"
    ok = propose("plain", "prompt", log, attempt=0, model_id="m", reasoning_effort="low",
                 command=_fake(tmp_path, json.dumps(GOOD)), codex_home=tmp_path)
    bad_edit = {**GOOD, "edits": [{**GOOD["edits"][0], "parameter": "encoder.weight"}]}
    bad = propose("plain", "prompt", log, attempt=1, model_id="m", reasoning_effort="low",
                  command=_fake(tmp_path, json.dumps(bad_edit)), codex_home=tmp_path)
    assert ok is not None and bad is None
    rows = [json.loads(line) for line in log.read_text().splitlines()]
    assert [row["valid"] for row in rows] == [True, False]
    assert "not intervention-eligible" in rows[1]["error"] and rows[0]["prompt"] == "prompt"


def test_usage_and_tool_free_audit_are_recorded_and_tool_use_rejected(tmp_path):
    log = tmp_path / "log.jsonl"
    assert propose("plain", "p", log, attempt=0, model_id="m", reasoning_effort="high",
                   command=_fake(tmp_path, json.dumps(GOOD)), codex_home=tmp_path) is not None
    tool = {"type": "item.completed", "item": {"id": "x", "type": "command_execution"}}
    assert propose("plain", "p", log, attempt=1, model_id="m", reasoning_effort="high",
                   command=_fake(tmp_path, json.dumps(GOOD), (tool,)), codex_home=tmp_path) is None
    rows = [json.loads(line) for line in log.read_text().splitlines()]
    assert rows[0]["usage"] == {"input_tokens": 3, "output_tokens": 2} and rows[0]["audit"]["tool_free"]
    assert not rows[1]["valid"] and "not tool-free" in rows[1]["error"]
    assert parse_codex_events("garbage")["tool_free"] is False
    assert parse_codex_events("")["tool_free"] is False
    incomplete = json.dumps({"type": "item.completed", "item": {"type": "agent_message", "text": json.dumps(GOOD)}})
    assert parse_codex_events(incomplete)["tool_free"] is False
    script = tmp_path / "incomplete.py"
    script.write_text(f"import sys; sys.stdin.read(); print({incomplete!r})")
    assert propose("plain", "p", log, attempt=2, model_id="m", reasoning_effort="high",
                   command=(sys.executable, str(script)), codex_home=tmp_path) is None


def test_llm_proposal_requires_declared_fields(tmp_path):
    missing = {k: v for k, v in GOOD.items() if k != "max_modification_budget"}
    assert propose("plain", "p", tmp_path / "l.jsonl", attempt=0, model_id="m", reasoning_effort="high",
                   command=_fake(tmp_path, json.dumps(missing)), codex_home=tmp_path) is None
