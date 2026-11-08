"""Verify saved engineering artifacts and write a concise, bounded status report."""
import argparse
import json
from pathlib import Path

from lewam.rich_supervision.provenance import atomic_json
from .checkpoints import sha256_file


def verified_files(directory):
    directory = Path(directory)
    completion = json.loads((directory / "completion.json").read_text())
    if completion["status"] != "complete":
        raise ValueError(f"incomplete artifact: {directory}")
    for name, expected in completion.get("files", {}).items():
        if Path(name).name != name or sha256_file(directory / name) != expected:
            raise ValueError(f"artifact hash mismatch: {directory / name}")
    return completion


def write_report(smoke, evidence, comparison, output):
    smoke, evidence, comparison, output = map(Path, (smoke, evidence, comparison, output))
    s = verified_files(smoke)
    verified_files(evidence)
    verified_files(comparison)
    for label in ("source", "copy"):
        if sha256_file(smoke / label / "trace.npz") != s[f"{label}_trace_sha256"]:
            raise ValueError("smoke trace mismatch")
    if not s["native_capture_command_parity"] or not all(s["equality"].values()):
        raise ValueError("native parity failed")
    bundle = json.loads((evidence / "bundle.json").read_text())
    summary = json.loads((comparison / "summary.json").read_text())
    if summary["stage"] != "engineering":
        raise ValueError("this report template is for engineering checks only")
    records = json.loads((comparison / "records.json").read_text())
    actions = 0
    for i, row in enumerate(records):
        for arm, detail in row["details"].items():
            j = list(dict.fromkeys(r["flow_seed"] for r in records)).index(row["flow_seed"])
            path = comparison / "evaluations" / f"{row['initialization']}_{j}_{arm}" / "trace.npz"
            if sha256_file(path) != detail["trace_sha256"]:
                raise ValueError("comparison trace mismatch")
            actions += detail["steps"]
    receipt = dict(status="verified", smoke=str(smoke.resolve()), evidence=str(evidence.resolve()),
        comparison=str(comparison.resolve()), smoke_actions=s["simulator_actions"], comparison_actions=actions,
        native_parity=True, source_copy_exact=True, evidence_case=bundle["case_index"],
        closed_loop_repair_demonstrated=False, llm_calls=0, paid_usd=0,
        completions={str(p.resolve()): sha256_file(p / "completion.json") for p in (smoke, evidence, comparison)})
    text = f"""# Paper 2 engineering status — 2026-11-08

Verified engineering progress; **no closed-loop repair result**.

| Check | Measured outcome |
|---|---|
| Native Square GPU/rendering | {s['gpu']}; EGL RGB and restoration exercised |
| Instrumented versus native policy | Exact commands over three replans |
| Source versus copied checkpoint | Exact states, actions, RGB, histories, noise and chunks |
| Smoke workload | {s['simulator_actions']} actions; {s['seconds']:.2f} seconds including setup |
| A/B/C/D evaluator | {actions} engineering actions; shared starts/noise and bounded edits verified |
| Failure evidence bundle | Exposed case {bundle['case_index']}; paired stages/actions, compact weights, activation/ablation evidence |
| Live LLM calls / paid spend | 0 / $0 |

The A/B/C/D preflight used synthetic source-action chunks shifted by +0.02, four-coordinate
budgets and four-action prefixes. These are implementation checks, not expert corrections,
task-success measurements, mechanism discovery or a fair research method comparison.
E/F checkpoints can use the same evaluator but no aligned live proposal was generated.
The first control preflight hit a dtype-rounding bound; its files remain in `controls/`.
The first comparison stopped on a boolean attention-mask subtraction before any rollout;
its failure receipt remains in `comparison/`. Corrected engineering runs use new paths.

The evidence bundle uses previously exposed Paper 1 trajectories and lossy historical video;
the same-start successful counterpart is an ordinary-continuation policy, not an expert.
Native stage labels are descriptive. No failure-specific causal mechanism is established.
New captures save lossless RGB and actual flow noise for future diagnostics. The simulator
warned that dataset metadata says robosuite 1.5.0 while the pinned runtime is 1.5.1;
the tested reset/prefix equality passed, but this is not full-horizon qualification.

Still required: fresh discovery/development data, task-relevant target provenance for D,
an aligned live LLM preflight, research budget matching and protocol locking, six-arm
closed-loop comparisons, independent confirmation and replication, focused literature
review and venue compliance. All proposed numeric gates remain our choices, unfrozen.
No corpus, development sweep, confirmation or paid work was launched.

External artifacts:

- Smoke: `{smoke.resolve()}`
- Evidence and both reviewable prompts: `{evidence.resolve()}`
- Control/evaluator preflight: `{comparison.resolve()}`

Reproduction and contract fields: [PIPELINE.md](PIPELINE.md). Historical LLM pilot:
[LLM_PILOT.md](LLM_PILOT.md); it remains exploratory and does not match the reference.
"""
    with output.open("x") as stream:
        stream.write(text)
    atomic_json(output.with_suffix(".receipt.json"), receipt)
    return receipt


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("smoke", "evidence", "comparison", "output"):
        p.add_argument(f"--{name}", required=True, type=Path)
    a = p.parse_args()
    print(json.dumps(write_report(a.smoke, a.evidence, a.comparison, a.output), indent=2))


if __name__ == "__main__":
    main()
