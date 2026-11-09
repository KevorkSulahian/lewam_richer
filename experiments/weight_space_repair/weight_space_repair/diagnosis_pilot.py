"""One-shot blinded diagnosis pilot. Abstention is valid; no weights are edited."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from lewam.rich_supervision.provenance import atomic_json
from .checkpoints import sha256_file
from .llm_harness import (HARNESS_DIR, MODEL_ID, REASONING_EFFORT, extract_json,
                          parse_codex_events, run_proposer)

PATHS = tuple(f"blocks.{i}.{part}" for i in range(4)
              for part in ("qkv_action", "out_action", "mlp_action"))
SCHEMA = {
    "schema_version": 1, "network_label": "X or Y", "assessment": "text",
    "edit_justified": False, "edit_assessment": "text; no edit is applied in this pilot",
    "hypotheses": [{"component": "one allowed path", "claim": "text",
                    "evidence_refs": [{"case_index": 0, "trajectory_slot": 0, "step": 0}],
                    "predicted_zero_minus_random_failure_contrast": "positive or negative or uncertain",
                    "distinguishing_test": "text", "limitations": "text"}],
    "additional_evidence_needed": "text",
}


def validate_reply(value, label, observations):
    if value.get("schema_version") != 1 or value.get("network_label") != label:
        raise ValueError("schema or blinded label mismatch")
    if type(value.get("edit_justified")) is not bool:
        raise ValueError("edit_justified must be boolean")
    for field in ("assessment", "edit_assessment", "additional_evidence_needed"):
        if not isinstance(value.get(field), str) or not value[field].strip():
            raise ValueError(f"missing {field}")
    hypotheses = value.get("hypotheses")
    if not isinstance(hypotheses, list) or len(hypotheses) > 2:
        raise ValueError("at most two hypotheses")
    keys = {(o["case_index"], o["trajectory_slot"], o["step"]) for o in observations}
    seen = set()
    for h in hypotheses:
        if h.get("component") not in PATHS or h["component"] in seen:
            raise ValueError("invalid or repeated component")
        seen.add(h["component"])
        for field in ("claim", "distinguishing_test", "limitations"):
            if not isinstance(h.get(field), str) or not h[field].strip():
                raise ValueError(f"missing hypothesis {field}")
        if h.get("predicted_zero_minus_random_failure_contrast") not in {"positive", "negative", "uncertain"}:
            raise ValueError("invalid directional prediction")
        refs = h.get("evidence_refs")
        if not isinstance(refs, list) or not refs:
            raise ValueError("at least one observation citation required")
        for ref in refs:
            if tuple(ref.get(k) for k in ("case_index", "trajectory_slot", "step")) not in keys:
                raise ValueError("unknown observation citation")
    return value


def prepare(evidence_root, output):
    source = json.loads((evidence_root / "completion.json").read_text())
    for name, digest in source["files"].items():
        if sha256_file(evidence_root / name) != digest:
            raise ValueError(f"changed evidence: {name}")
    evidence = json.loads((evidence_root / "evidence.json").read_text())
    output.mkdir(parents=True, exist_ok=False)
    for label in ("X", "Y"):
        old = (evidence_root / f"order_1_{label}_diagnostic.txt").read_text()
        supplied = old.split("FAILURE DESCRIPTION\n", 1)[1].split("\n\nEDITABLE PARAMETERS AND SHAPES", 1)[0]
        prompt = (
            "You are diagnosing one blinded visual robot policy. This is an exploratory diagnosis pilot, "
            "not a repair attempt. You have no tools and receive no feedback. Use only supplied evidence. "
            "Return at most two testable component hypotheses, or an empty hypotheses list if evidence is insufficient. "
            "Abstention is valid. Do not invent causal certainty, numerical calculations, weight edits or unseen outcomes. "
            "Assess whether a sparse weight edit is justified. Compact weight entries and zero-ablation magnitude "
            "alone do not identify corrective coordinates. Native outcomes belong only to each trajectory's generator. "
            "Only self_trajectory_slot provides this network's own rollout outcomes.\n\n"
            "The next bounded test uses each network's own 48 snapshots (16 cases x first/middle/last), "
            "identical images and flow noise, three norm-matched Gaussian output replacements per nominated module. "
            "The predeclared contrast is (mean zero effect on failures minus on successes) minus "
            "(mean random-replacement effect on failures minus on successes), with equal case weighting. "
            "Effects are prediction relative L2, not task improvement. State-output zeroing is a negative control. "
            "Give a directional prediction or uncertain; this test can reject a sensitivity claim but cannot "
            "establish a beneficial repair. Any proposed other test is saved as future work.\n\n"
            f"Allowed components: {json.dumps(PATHS)}\nNetwork label: {label}\n"
            "Reply with exactly one JSON object matching this schema (text placeholders are instructions):\n"
            + json.dumps(SCHEMA) + "\n\nSUPPLIED EVIDENCE\n" + supplied
        )
        (output / f"{label}_prompt.txt").write_text(prompt)
    atomic_json(output / "intent.json", dict(status="prepared", model=MODEL_ID, effort=REASONING_EFFORT,
        labels=dict(X="original", Y="new FIT-rich s7 pass5"), attempts_per_network=1,
        timeout_seconds_per_attempt=600, paid_api_modal_cap_usd=0, automatic_retries=0,
        source_root=str(evidence_root), evidence_sha256=sha256_file(evidence_root/"evidence.json"),
        counterbalancing="order 1 only; order 2 is not executed", hypothesis_limit_per_network=2,
        random_draws=3, random_seed=20261108, bootstrap_replicates=4000,
        controls_scope="own 48 snapshots per network; no hypothesis means no targeted intervention",
        simulator_actions=0, optimizer_updates=0, weight_edits=0,
        prompts={label: sha256_file(output/f"{label}_prompt.txt") for label in ("X", "Y")}))


def invoke(output, home):
    intent = json.loads((output/"intent.json").read_text())
    if sha256_file(home/"config.toml") != sha256_file(HARNESS_DIR/"codex_config.toml"):
        raise ValueError("private configuration differs")
    source = json.loads((Path(intent["source_root"])/"evidence.json").read_text())
    if sha256_file(Path(intent["source_root"])/"evidence.json") != intent["evidence_sha256"]:
        raise ValueError("changed evidence")
    for label, identity in (("X", "original"), ("Y", "rich")):
        started = output/f"{label}_started.json"
        if started.exists():
            raise ValueError(f"attempt already started: {label}; inspect saved receipt, never retry")
        prompt_path = output/f"{label}_prompt.txt"
        if sha256_file(prompt_path) != intent["prompts"][label]:
            raise ValueError("changed prompt")
        atomic_json(started, dict(label=label, attempt=1, prompt_sha256=intent["prompts"][label],
                                model=MODEL_ID, effort=REASONING_EFFORT,
                                config_sha256=sha256_file(home/"config.toml")))
        print(f"Starting blinded network {label}, one high-effort attempt", flush=True)
        raw = run_proposer(prompt_path.read_text(), codex_home=home, timeout=600)
        atomic_json(output/f"{label}_raw.json", raw)
        events = parse_codex_events(raw["stdout"])
        result = dict(label=label, valid=False, seconds=raw["seconds"], usage=events["usage"],
                      audit={k:v for k,v in events.items() if k not in {"text", "usage"}})
        (output/f"{label}_reply.txt").write_text(events["text"])
        try:
            if raw["returncode"] or not events["tool_free"] or events["item_errors"] or any(
                    events["event_types"].get(k) for k in ("error", "turn.failed")):
                raise ValueError("CLI/turn/tool-free audit failed; inspect raw receipt")
            result["diagnosis"] = validate_reply(extract_json(events["text"]), label,
                                                  source["models"][identity]["observations"])
            result["valid"] = True
        except (ValueError, TypeError, KeyError) as exc:
            result["error"] = str(exc)
        atomic_json(output/f"{label}_result.json", result)
        print(json.dumps({k:v for k,v in result.items() if k not in {"diagnosis", "audit"}}), flush=True)


def retain_exploratory_replies(output):
    """Separate post-hoc recovery, never rewrite the original strict-failure receipts.

    Codex 0.167 emits this fail-closed startup error before turn.started even
    with code_mode=false. Its exact presence is not a successful strict run.
    Retaining schema-valid text for exploratory controls consumes no new call.
    """
    warning = ("Code Mode is unavailable because code-mode host is disabled. Code mode will fail closed; "
               "enable `features.code_mode_host` and install `codex-code-mode-host`.")
    intent = json.loads((output/"intent.json").read_text())
    source = json.loads((Path(intent["source_root"])/"evidence.json").read_text())
    recovery = output/"exploratory_replies.json"
    if recovery.exists():
        raise ValueError("exploratory recovery already recorded")
    results = []
    for label, identity in (("X", "original"), ("Y", "rich")):
        raw = json.loads((output/f"{label}_raw.json").read_text())
        parsed = parse_codex_events(raw["stdout"])
        events = [json.loads(line) for line in raw["stdout"].splitlines() if line.strip()]
        error_positions = [i for i,e in enumerate(events) if e.get("item", {}).get("type") == "error"]
        start_positions = [i for i,e in enumerate(events) if e.get("type") == "turn.started"]
        if (raw["returncode"] or not parsed["tool_free"] or parsed["item_errors"] != [warning]
                or len(start_positions) != 1 or not error_positions
                or max(error_positions) >= start_positions[0]
                or any(parsed["event_types"].get(k) for k in ("turn.failed", "error"))):
            raise ValueError("not the exact fail-closed pre-turn startup condition")
        results.append(dict(label=label, valid=True, strict_run_valid=False,
            diagnosis=validate_reply(extract_json(parsed["text"]), label, source["models"][identity]["observations"])))
    atomic_json(recovery, dict(status="post_hoc_exploratory_only", strict_results_unchanged=True,
        reason=warning, no_retry=True, results=results,
        receipt_hashes={label:sha256_file(output/f"{label}_result.json") for label in ("X", "Y")}))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=("prepare", "invoke"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--evidence-root", type=Path)
    parser.add_argument("--codex-home", type=Path)
    args = parser.parse_args()
    if args.mode == "prepare":
        prepare(args.evidence_root, args.output)
    else:
        invoke(args.output, args.codex_home)
