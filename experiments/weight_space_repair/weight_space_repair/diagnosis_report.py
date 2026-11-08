"""Verified small tracked report from retained diagnosis/control artifacts."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from lewam.rich_supervision.provenance import atomic_json
from .checkpoints import sha256_file


def build(pilot, report):
    completion = json.loads((pilot/"controls_completion.json").read_text())
    rows = json.loads((pilot/"control_observations.json").read_text())
    intent = json.loads((pilot/"intent.json").read_text())
    recovery = json.loads((pilot/"exploratory_replies.json").read_text())
    if completion["status"] != "complete" or completion["exact_saved_predictions"] != 96:
        raise ValueError("incomplete native control audit")
    for label in ("X", "Y"):
        if sha256_file(pilot/f"{label}_prompt.txt") != intent["prompts"][label]:
            raise ValueError("prompt changed")
        if sha256_file(pilot/f"{label}_result.json") != recovery["receipt_hashes"][label]:
            raise ValueError("strict result changed")
    summaries = completion["summaries"]
    for summary in summaries:
        selected = [r for r in rows if r["label"] == summary["label"] and r["component"] == summary["component"]]
        # Independent regrouping of raw observations, without the controls summarizer.
        case_effects = {}
        for row in selected:
            if len(row["random"]) != 3 or not np.isfinite([row["zero"], *row["random"]]).all():
                raise ValueError("invalid random controls")
            case_effects.setdefault(row["case_index"], []).append(row)
        if len(case_effects) != 16 or any(len(v) != 3 for v in case_effects.values()):
            raise ValueError("not 16 cases with three snapshots each")
        groups = {True: [], False: []}
        for group in case_effects.values():
            zero = sum(r["zero"] for r in group)/len(group)
            random = sum(sum(r["random"])/3 for r in group)/len(group)
            groups[group[0]["success"]].append(zero-random)
        contrast = sum(groups[False])/len(groups[False])-sum(groups[True])/len(groups[True])
        if abs(contrast-summary["difference_of_contrasts"]) > 1e-12:
            raise ValueError("independent arithmetic mismatch")
    results = [json.loads((pilot/f"{label}_result.json").read_text()) for label in ("X", "Y")]
    summary = dict(status="complete_exploratory_strict_calls_invalid", strict_valid_calls=sum(r["valid"] for r in results),
        live_attempts=2, model=intent["model"], effort=intent["effort"],
        edit_justified={r["label"]:r["diagnosis"]["edit_justified"] for r in recovery["results"]},
        usage={r["label"]:r["usage"] for r in results}, contrasts=summaries,
        controls={k:v for k,v in completion.items() if k != "summaries"},
        source_root=str(pilot.resolve()), config_startup_error=recovery["reason"],
        validation="96 exact saved predictions; independent case-weighted contrast recomputation; 3 draws/observation",
        inputs={p.name:sha256_file(p) for p in pilot.iterdir() if p.is_file()})
    output = report.parent/"diagnosis_results"
    output.mkdir(exist_ok=False)
    atomic_json(output/"summary.json", summary)
    atomic_json(output/"llm_replies.json", recovery)
    plt.rcParams.update({"font.size": 11, "axes.spines.top": False, "axes.spines.right": False})
    fig, axes = plt.subplots(1, 2, figsize=(12, 5.1), gridspec_kw={"width_ratios": [1.1, 1]})
    names = ["Original\nblock 0 action output", "New FIT-rich\nblock 1 action output"]
    x = np.arange(len(summaries)); width = .34
    for offset, key, label, color, hatch in ((-width/2, "zero_failure_minus_success", "Zero output", "#24638d", ""),
            (width/2, "random_failure_minus_success", "Random replacement (3 draws)", "#c17b2b", "//")):
        values = [s[key] for s in summaries]
        bars = axes[0].bar(x+offset, values, width, label=label, color=color, hatch=hatch)
        axes[0].bar_label(bars, fmt="%.3f", padding=4, fontsize=10)
    axes[0].set(xticks=x, xticklabels=names, ylabel="Relative L2 contrast: failure minus success",
                title="Sensitivity of the nominated components")
    axes[0].legend(frameon=False, fontsize=9, loc="upper left")
    low, high = axes[0].get_ylim(); axes[0].set_ylim(min(0, low), high*1.4 if high > 0 else high)
    for i,s in enumerate(summaries):
        point=s["difference_of_contrasts"]; lo,hi=s["ci95_case_bootstrap"]
        axes[1].errorbar(point, i, xerr=np.array([[point-lo], [hi-point]]), fmt="o", capsize=5,
                         color="#24638d" if i == 0 else "#704e91", markersize=7)
        axes[1].annotate(f"{point:+.4f}  [{lo:+.4f}, {hi:+.4f}]", (point,i),
                         xytext=(0,18), textcoords="offset points", ha="center", fontsize=10)
    axes[1].axvline(0, color="#555555", linestyle="--", linewidth=1)
    axes[1].set(yticks=x, yticklabels=["Original", "New FIT-rich"], ylim=(-.5,1.55),
                xlabel="Zero contrast minus random contrast (relative L2)",
                title="Excess sensitivity: descriptive 95% intervals")
    axes[0].axhline(0, color="#555555", linewidth=.8)
    fig.suptitle("Two blinded LLM diagnoses: no weight edit justified", x=.5, y=.99, fontsize=16)
    fig.text(.05,.025,"16 exposed cases/model; 3 snapshots/case. Intervals resample cases within outcome groups.\n"
             "Strict CLI calls invalid due to a fail-closed startup error; hypotheses retained only for exploratory controls.", fontsize=10)
    fig.tight_layout(rect=(0,.13,1,.94))
    fig.savefig(output/"control_contrasts.png", dpi=170)
    plt.close(fig)
    lines = ["# Original versus FIT-rich LLM diagnosis pilot", "",
        "Both blinded replies declined to justify a sparse weight edit and nominated different action-stream components. "
        "The new random controls leave both excess-sensitivity estimates unresolved. No causal mechanism or repair is established.", "",
        "![Measured sensitivity contrasts and descriptive uncertainty](diagnosis_results/control_contrasts.png)", "",
        "| Model | Nominated component | Zero − random contrast | Descriptive 95% case-bootstrap interval | LLM direction |",
        "|---|---|---:|---:|---|"]
    for s in summaries:
        lo,hi=s["ci95_case_bootstrap"]
        lines.append(f"| {s['identity']} | `{s['component']}` | {s['difference_of_contrasts']:+.5f} | [{lo:+.5f}, {hi:+.5f}] | {s['llm_prediction']} |")
    lines += ["", "The original reply predicts positive failure-enriched sensitivity in block 0’s action-output projection. "
        "The FIT-rich reply nominates block 1’s output projection but declares the contrast direction uncertain. "
        "Its prose mentions a possible positive excess; the recorded structured prediction remains uncertain. "
        "Different nominations in one attempt per network do not demonstrate different learned failure mechanisms.", "",
        "## Harness outcome", "",
        "Two subscription CLI calls requested `gpt-6-astra` with high effort, one each, tool-free and without retries. "
        "Both exited successfully with a completed turn and no tool events. Both also emitted a pre-turn error: "
        "`Code Mode is unavailable because code-mode host is disabled`. The strict harness therefore records **0/2 valid calls**. "
        "Those receipts remain unchanged. A separate post-hoc artifact checks the exact fail-closed warning, its pre-turn position, "
        "completed usage, no tool use, schema and observation citations before retaining the replies for exploratory controls. "
        "This recovery does not promote the calls to protocol-valid results.", "",
        "| Blinded label | Input tokens | Output tokens | Reasoning output tokens |",
        "|---|---:|---:|---:|"]
    for r in results:
        u=r["usage"]; lines.append(f"| {r['label']} | {u['input_tokens']} | {u['output_tokens']} | {u['reasoning_output_tokens']} |")
    lines += ["", "Only order 1 was invoked: X=original, Y=new FIT-rich s7/pass5. Prepared swapped prompts were not invoked. "
        "The diagnosis prompt intentionally permits abstention and requires no edit; this is an adaptation, not an exact reference repair protocol. "
        "The earlier low-effort pilot remains exploratory and separate.", "",
        "## Measured controls and limits", "",
        "Each network uses its own 48 saved observations across all 16 discovery trajectories, independently encoded from exact RGB. "
        "All 96 baseline chunks reproduce exactly with saved flow noise. Zero effects and exact state-output negative controls "
        "are reused from completed evidence; no zero-ablation sweep is repeated. One nominated component per model receives "
        "three Gaussian replacements per observation, matching the module output norm per sample at each flow call: **288 new predictions**. "
        "The failure-minus-success differences use equal case weighting; 4,000 bootstrap draws resample cases within outcome groups, "
        "seed 20261108. Independent arithmetic recomputation matches retained raw rows.", "",
        "The intervals are descriptive: hypotheses were selected using these same exposed zero effects. Failure and success groups "
        "visit different states and stages, and norm-matched random activations can be off manifold. Random controls test sensitivity, "
        "not beneficial correction. The FIT-rich checkpoint is newly trained SHA8c489405, not lost historical D SHA2fa4eefc. "
        "Source checkpoints remain immutable. There were no new simulator actions, optimizer updates, weight edits or paid API/Modal jobs.", "",
        "The next engineering step is to resolve the CLI’s disabled-Code-Mode startup error without enabling tools. "
        "Any new model attempt needs a separately recorded scope; no retry is queued. Research next needs corrective or rescue interventions "
        "and matched native outcomes before a weight-space repair claim. The full A–F and independent confirmation studies remain pending. "
        "Numerical sampling/budget/interval choices here are our pilot choices, not gates from the original specification or paper.", "",
        "## Reproducible evidence", "", f"Full prompts, raw replies, usage and control observations: `{pilot.resolve()}`.", "",
        "Small tracked evidence: [summary and hashes](diagnosis_results/summary.json), "
        "[schema-checked replies and strict-failure provenance](diagnosis_results/llm_replies.json), "
        "[frozen pilot contract](DIAGNOSIS_PILOT_20261108_CONTRACT.json)."]
    report.write_text("\n".join(lines)+"\n")
    atomic_json(pilot/"report_receipt.json", dict(report=str(report.resolve()), report_sha256=sha256_file(report),
        outputs={p.name:sha256_file(p) for p in output.iterdir()}, independent_arithmetic_verified=True))


if __name__ == "__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--pilot", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True)
    build(**vars(parser.parse_args()))
