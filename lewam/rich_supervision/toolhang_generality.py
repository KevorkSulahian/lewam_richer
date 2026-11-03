"""Prospective Tool Hang paired-source qualification contracts."""
import json
from pathlib import Path

import numpy as np


RUN_ID = "toolhang_generality_v1"


def load_contract(root: Path):
    path = root / "experiments/rich_supervision/research_v2/TOOL_HANG_GENERALITY_CONTRACT.json"
    contract = json.loads(path.read_text())
    if contract["experiment"] != RUN_ID or contract["stage"] != "paired_source_qualification_only":
        raise ValueError("Unexpected Tool Hang qualification contract")
    return contract


def qualification_plan(contract, unfinished):
    expected = {(f"train_{index:03d}", takeover, seed)
                for index in range(contract["initializations"])
                for takeover, seed in zip(contract["takeover_actions"], contract["flow_seeds"])}
    if set(unfinished) != expected:
        raise ValueError("Unfinished-state inventory differs from the frozen prefix plan")
    rows = []
    for episode_id, takeover, seed in sorted(unfinished):
        for source in ("reset", "progress"):
            rows.append(dict(episode_id=episode_id, takeover=takeover, flow_seed=seed,
                             source=source, label=f"{episode_id}_t{takeover}_s{seed}_{source}"))
    return rows


def source_gate(records, initializations):
    keys = {(r["episode_id"], r["takeover"], r["flow_seed"]) for r in records}
    if len(records) != 2 * len(keys):
        raise ValueError("Expected exactly one reset and one progress record per state")
    joint = set()
    counts = {"reset": 0, "progress": 0, "joint": 0, "reset_only": 0,
              "progress_only": 0, "both_failed": 0}
    for key in keys:
        pair = [r for r in records if (r["episode_id"], r["takeover"], r["flow_seed"]) == key]
        if {r["source"] for r in pair} != {"reset", "progress"}:
            raise ValueError("Incomplete source pair")
        if len({r["start_state_sha256"] for r in pair}) != 1:
            raise ValueError("Paired source states differ")
        outcomes = {r["source"]: bool(r["native_success"]) for r in pair}
        for source, success in outcomes.items():
            counts[source] += int(success)
        if all(outcomes.values()):
            counts["joint"] += 1
            joint.add(key[0])
        elif outcomes["reset"]:
            counts["reset_only"] += 1
        elif outcomes["progress"]:
            counts["progress_only"] += 1
        else:
            counts["both_failed"] += 1
    return dict(passed=len(joint) >= 4, joint_success_initializations=sorted(joint),
                joint_success_initialization_count=len(joint), required_initializations=4,
                planned_initializations=initializations, counts=counts)


def validate_source_trace(trace):
    required = {"states", "actions", "rgb", "native_success", "source", "start_state"}
    if set(trace) < required:
        raise ValueError("Incomplete source trace")
    states, actions = trace["states"], trace["actions"]
    rgb, flags, source = trace["rgb"], trace["native_success"], trace["source"]
    count = len(actions)
    if not (len(states) == len(rgb) == len(flags) == len(source) == count):
        raise ValueError("Pre-action state/image/action/source lengths differ")
    if actions.shape != (count, 7) or rgb.shape != (count, 224, 224, 3):
        raise ValueError("Invalid source trace shapes")
    if rgb.dtype != np.uint8 or flags.dtype != bool or source.dtype != bool:
        raise ValueError("Invalid source trace dtypes")
    if not np.isfinite(states).all() or not np.isfinite(actions).all() or np.abs(actions).max() > 1.000001:
        raise ValueError("Invalid state or action values")
    if not np.array_equal(states[0], trace["start_state"]):
        raise ValueError("First pre-action state differs from paired start")
    np.testing.assert_allclose(np.diff(states[:, 0]), .05, atol=1e-10, rtol=0)
    return count >= 3 and bool(flags[-3:].all()) and not bool(source[-3:].any())


def initial_reference_step(task):
    if bool(task._check_frame_assembled()):
        return "tool"
    return "frame"
