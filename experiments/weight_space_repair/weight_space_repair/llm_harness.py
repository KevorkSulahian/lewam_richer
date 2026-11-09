"""Tool-less LLM proposer: fixed prompt in, validated JSON proposal out, everything logged."""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import subprocess
import tempfile
import time
from typing import Any

from .proposals import EditBudget, EditProposal, parse_proposal

ARMS = ("plain", "diagnostic")
MODEL_ID = "gpt-6-astra"
REASONING_EFFORT = "high"  # RikiyaT/lm_understand-logs Experiment 4 (policy repair) used high
DEFAULT_COMMAND = (
    "codex", "exec", "--ephemeral", "--strict-config", "--skip-git-repo-check", "--json", "-s", "read-only",
    "-m", MODEL_ID, "-c", f'model_reasoning_effort="{REASONING_EFFORT}"', "-",
)
HARNESS_DIR = Path(__file__).resolve().parent.parent / "harness"

_SCHEMA = (
    '{"schema_version": 1, "proposal_id": str, "hypothesis": str, "intended_effect": str, '
    '"predicted_tradeoffs": str, "diagnostic_justification": str, '
    '"max_modification_budget": {"max_changed_parameters": int, "max_abs_delta": float, "max_l2_delta": float}, '
    '"edits": [{"parameter": str, "operation": "add"|"set", '
    '"indices": [[int, ...], ...], "values": [float, ...], "rationale": str}]}'
)


def build_prompt(arm: str, budget: EditBudget, parameter_shapes: dict[str, list[int]],
                 failure_summary: str, diagnostics: str | None = None) -> str:
    """Identical text for both arms except the diagnostic section."""
    if arm not in ARMS:
        raise ValueError(f"unknown arm: {arm}")
    if (arm == "diagnostic") != (diagnostics is not None):
        raise ValueError("diagnostics must be given exactly for the diagnostic arm")
    shapes = "\n".join(f"- {name}: {shape}" for name, shape in sorted(parameter_shapes.items()))
    sections = [
        "Below is the description of a visual robot policy that fails on a manipulation task, the evidence we have, "
        "and the parameters you may edit.\n\n"
        "YOUR TASK: change the network's weights by hand so that the policy fails less on the described failures. "
        "First explain why the policy fails (this is the hypothesis field, which comes first in your reply). Then keep "
        "the parts that already work and fix only the part that causes the failure, with a sparse, targeted edit. "
        "Behavior on cases that already succeed must be preserved. You have no tools: no code execution, no "
        "calculator, no simulator, nothing to run. This is a single response; you will get no feedback. Your edit is "
        "applied to the network and measured on new episodes.",
        f"FAILURE DESCRIPTION\n{failure_summary}",
    ]
    if diagnostics is not None:
        sections.append(f"DIAGNOSTIC EVIDENCE\n{diagnostics}")
    sections += [
        f"EDITABLE PARAMETERS AND SHAPES\n{shapes}",
        f"BUDGET (enforced)\nAt most {budget.max_changed_parameters} changed coordinates, |delta| <= "
        f"{budget.max_abs_delta} per coordinate, total L2 <= {budget.max_l2_delta}. Declare the budget your edit "
        "actually needs in max_modification_budget; it must not exceed this one.",
        "REPLY FORMAT\nReply with exactly one JSON object and nothing else, matching: " + _SCHEMA,
    ]
    return "\n\n".join(sections)


def extract_json(text: str) -> Any:
    """Parse the first balanced JSON object in a response, tolerating code fences and prose."""
    start = text.find("{")
    decoder = json.JSONDecoder()
    while start != -1:
        try:
            value, _ = decoder.raw_decode(text[start:])
            if isinstance(value, dict):
                return value
        except json.JSONDecodeError:
            pass
        start = text.find("{", start + 1)
    raise ValueError("no JSON object found in response")


def parse_codex_events(stdout: str) -> dict[str, Any]:
    """Reply text, token usage and the tool-free audit from a ``codex exec --json`` event stream."""
    messages, usage, tool_items, errors, malformed = [], None, {}, [], 0
    types: dict[str, int] = {}
    for line in stdout.splitlines():
        if not line.strip():
            continue
        try:
            event = json.loads(line)
        except json.JSONDecodeError:
            malformed += 1
            continue
        types[event.get("type", "?")] = types.get(event.get("type", "?"), 0) + 1
        if event.get("type") == "turn.completed":
            usage = event.get("usage")
        item = event.get("item") or {}
        kind = item.get("type")
        if event.get("type") == "item.completed" and kind == "agent_message":
            messages.append(item.get("text", ""))
        elif event.get("type") == "item.completed" and kind == "error":
            errors.append(item.get("message", ""))
        elif kind and kind not in {"agent_message", "error", "reasoning"}:
            tool_items[kind] = tool_items.get(kind, 0) + 1
    turn_completed = types.get("turn.completed", 0) == 1 and isinstance(usage, dict)
    return {"text": "\n".join(messages), "usage": usage, "event_types": types, "tool_items": tool_items,
            "tool_free": turn_completed and not tool_items and malformed == 0, "turn_completed": turn_completed,
            "item_errors": errors}


def run_proposer(prompt: str, *, command: tuple[str, ...] = DEFAULT_COMMAND, codex_home: Path | None = None,
                 timeout: float = 600.0) -> dict[str, Any]:
    """Run the proposer CLI with the tool-less config; the prompt goes on stdin."""
    env = dict(os.environ)
    env["CODEX_HOME"] = str(Path(codex_home or HARNESS_DIR).resolve())
    started = time.monotonic()
    with tempfile.TemporaryDirectory() as empty_directory:  # nothing readable beyond the prompt
        try:
            completed = subprocess.run(command, input=prompt, capture_output=True, text=True, env=env,
                                       timeout=timeout, check=False, cwd=empty_directory)
        except subprocess.TimeoutExpired as exc:
            decode = lambda value: value.decode(errors="replace") if isinstance(value, bytes) else value or ""
            return {"returncode": -1, "stdout": decode(exc.stdout), "stderr": decode(exc.stderr),
                    "seconds": time.monotonic() - started, "failure": "timeout"}
        except OSError as exc:
            return {"returncode": -1, "stdout": "", "stderr": str(exc),
                    "seconds": time.monotonic() - started, "failure": "launch_error"}
    return {"returncode": completed.returncode, "stdout": completed.stdout, "stderr": completed.stderr,
            "seconds": time.monotonic() - started}


def propose(arm: str, prompt: str, log_path: Path, *, attempt: int, model_id: str, reasoning_effort: str,
            command: tuple[str, ...] = DEFAULT_COMMAND, codex_home: Path | None = None,
            allow_negative_control: bool = False) -> EditProposal | None:
    """One logged proposal attempt. Invalid or failed attempts are kept and return None."""
    response = run_proposer(prompt, command=command, codex_home=codex_home)
    events = parse_codex_events(response["stdout"])
    record: dict[str, Any] = {
        "arm": arm, "attempt": attempt, "model_id": model_id, "reasoning_effort": reasoning_effort,
        "prompt": prompt, "prompt_sha256": hashlib.sha256(prompt.encode()).hexdigest(), **response,
        "reply": events["text"], "usage": events["usage"],
        "audit": {key: events[key] for key in ("event_types", "tool_items", "tool_free", "turn_completed", "item_errors")},
    }
    proposal = None
    try:
        if response["returncode"] != 0:
            raise ValueError(f"proposer exited with code {response['returncode']}")
        if not events["tool_free"]:
            raise ValueError(f"turn is not tool-free: {events['tool_items']}")
        if events["item_errors"] or events["event_types"].get("turn.failed") or events["event_types"].get("error"):
            raise ValueError("proposer emitted error events")
        proposal = parse_proposal(extract_json(events["text"]), allow_negative_control=allow_negative_control,
                                  require_declared_fields=True)
        record["valid"] = True
    except ValueError as exc:
        record.update(valid=False, error=str(exc))
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("a", encoding="utf-8") as file:
        file.write(json.dumps(record, sort_keys=True, allow_nan=False) + "\n")
    return proposal
