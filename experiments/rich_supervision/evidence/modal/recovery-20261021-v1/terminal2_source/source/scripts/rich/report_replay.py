"""Render the measured replay-prefix diagnostic as a standalone research figure."""
from pathlib import Path
import argparse
import json
import sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from lewam.rich_supervision.provenance import atomic_json, file_sha256, utc_now
from lewam.rich_supervision.replay import compare_numeric


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-id", default="replay-prefix-20261020-v2")
    args = parser.parse_args()
    import modal
    volume = modal.Volume.from_name("lewam-rich-supervision-storage")
    exp = ROOT / "experiments/rich_supervision"
    ev = exp / "evidence/modal" / args.run_id / "replay_diagnostic"
    summary = json.loads((ev / "summary.json").read_text())
    assert summary["status"] == "passed" and len(summary["completed"]) == 6
    assert not summary["task_success_benchmark"] and not summary["test_evaluated"]
    bulk = ROOT.parent / "artifacts/replay_diagnostic" / args.run_id
    bulk.mkdir(parents=True, exist_ok=True)
    persistent = json.loads((ev / "persistent_artifacts.json").read_text())
    for relative, metadata in persistent.items():
        path = bulk / relative; path.parent.mkdir(parents=True, exist_ok=True)
        remote = f"/results/rich_supervision/modal/{args.run_id}/replay_diagnostic/{relative}"
        if not path.exists(): path.write_bytes(b"".join(volume.read_file(remote)))
        assert file_sha256(path) == metadata["sha256"]
    variants = ["native", "seeded", "deterministic"]
    outcomes = [json.loads((ev / f"{variant}_{repeat}/outcome.json").read_text()) for variant in variants for repeat in [0,1]]
    assert all(o["status"] == "passed" and o["prefix_actions"] == 32 and o["unique_starts"] == 20 for o in outcomes)
    assert len({o["checkpoint_sha256"] for o in outcomes}) == 1
    assert len({o["manifest_sha256"] for o in outcomes}) == 1
    assert all(o["flow_seed"] == 70007 and not o["test_evaluated"] and not o["task_success_benchmark"] for o in outcomes)
    for key in ["native_evaluator", "native_environment", "native_policy", "world"]:
        assert len({o["source_sha256"][key] for o in outcomes}) == 1
    assert all(o["deterministic_algorithms"] for o in outcomes if o["variant"] == "deterministic")
    native_receipt = summary["comparisons"]["native"]
    assert native_receipt["actions"]["equal"] and native_receipt["states"]["equal"]
    assert native_receipt["initial_rng_equal"] == 0
    labels = ["Current setup", "Explicit seeds", "Seeds + deterministic GPU"]
    colors = ["#64748b", "#b45309", "#0072b2"]
    matrix = []; rows = []
    for variant in variants:
        receipt = json.loads((ev / f"{variant}_comparison.json").read_text())
        with np.load(bulk / f"{variant}_0/traces.npz") as left, np.load(bulk / f"{variant}_1/traces.npz") as right:
            assert set(left.files) == set(right.files)
            # Independent recomputation from SHA-verified raw numeric arrays.
            for key in ["actions", "states"]:
                assert compare_numeric(left[key], right[key]) == receipt[key]
            action_equal = np.all((left["actions"] == right["actions"]) | (np.isnan(left["actions"]) & np.isnan(right["actions"])), axis=(0, 2))
            state_equal = np.all(left["states"] == right["states"], axis=(0, 2))
            def initial_count(prefix):
                counts = []
                for i in range(20):
                    keys = [k for k in left.files if k.startswith(f"{prefix}{i}_")]
                    assert keys, f"No recorded fields for {prefix}{i}"
                    counts.append(all(np.array_equal(left[k], right[k], equal_nan=True) for k in keys))
                return sum(counts)
            counts = [receipt["initial_state_equal"], receipt["initial_rgb_equal"], initial_count("initial_controller_"), initial_count("initial_hidden_"), int(action_equal.sum()), int(state_equal.sum())]
            matrix.append(counts)
            rows.append({"variant": variant, "identical_environment_counts": counts,
                "actions": receipt["actions"], "states": receipt["states"], "policy_inputs": receipt["policy_inputs"],
                "initial_private_rng_equal": receipt["initial_rng_equal"]})
    cross_settings = {}
    for name in ["seeded", "deterministic"]:
        with np.load(bulk / "native_0/traces.npz") as native, np.load(bulk / f"{name}_0/traces.npz") as candidate:
            cross_settings[name] = {key: compare_numeric(native[key], candidate[key]) for key in ["actions", "states"]}
    atomic_json(ev / "cross_setting_comparison.json", {"status": "compared", "comparisons_to_native_0": cross_settings,
        "scope": "Descriptive comparisons of existing diagnostic traces, not additional trials or full-task outcomes."})
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "axes.spines.top": False, "axes.spines.right": False})
    fig = plt.figure(figsize=(12, 8.3), facecolor="white")
    grid = fig.add_gridspec(2, 2, height_ratios=[1.1, 1], hspace=.67, wspace=.3)
    ax = fig.add_subplot(grid[0, :])
    palette = LinearSegmentedColormap.from_list("agreement", ["#fff7ed", "#0072b2"])
    ax.imshow(matrix, vmin=0, vmax=20, cmap=palette, aspect="auto")
    ax.set_yticks(range(3), labels); ax.set_xticks(range(6), ["Restored\nstate", "Initial raw\nimage", "Initial\ncontroller", "Initial hidden\nMuJoCo arrays", "All 32\nactions", "All 32\nstates"])
    for r in range(3):
        for c in range(6): ax.text(c, r, f"{matrix[r][c]}/20", ha="center", va="center", color="white" if matrix[r][c] >= 12 else "#172033", fontsize=12)
    ax.set_xticks(np.arange(-.5, 6, 1), minor=True); ax.set_yticks(np.arange(-.5, 3, 1), minor=True)
    ax.grid(which="minor", color="white", linewidth=.7, alpha=.45); ax.tick_params(which="minor", length=0)
    ax.set_title("Exact repeat agreement · environments with identical values in both runs", loc="left", pad=14)
    for col, key, title, unit in [(0, "actions", "Emitted action difference", "Maximum absolute action difference"), (1, "states", "Pre-action simulator state difference", "Maximum absolute state difference · mixed units")]:
        ax = fig.add_subplot(grid[1, col])
        for variant, label, color, style in zip(variants, labels, colors, ["-", "--", ":"]):
            values = summary["comparisons"][variant]["per_step_max_absolute_difference"][key]
            ax.plot(range(32), values, color=color, linestyle=style, label=label, linewidth=1.8)
        ax.set_title(title, loc="left", pad=10); ax.set_xlabel("Action index · zero based")
        ax.set_ylabel(unit); ax.set_yscale("symlog", linthresh=1e-8); ax.set_xlim(0, 31); ax.grid(alpha=.16)
        upper = max(max(summary["comparisons"][variant]["per_step_max_absolute_difference"][key]) for variant in variants)
        ax.set_ylim(0, upper * 1.2 if upper else 1e-7)
        if not upper: ax.text(.04,.48,"Exact difference = 0 at every step",transform=ax.transAxes,fontsize=9,color="#475569")
        ax.legend(fontsize=8, loc="best")
    fig.suptitle("Frozen-policy replay: short-prefix diagnostic", x=.02, ha="left", fontsize=19, fontweight="bold", y=.98)
    fig.text(.02, .925, "Same checkpoint, same 20 familiar starts, same flow seed · two fresh processes per setting", color="#475569")
    fig.text(.02, .015, "Measured: 32 actions per start. Exact equality uses full precision; curves use a symmetric log scale near zero.\nNo task-success estimate, no training, no sealed test. A repeatable prefix does not prove full-trajectory determinism.", fontsize=9, color="#475569")
    fig.subplots_adjust(top=.85, bottom=.13, left=.2, right=.98)
    figure = exp / "figures/replay_prefix_diagnostic.png"; fig.savefig(figure, dpi=160); plt.close(fig)
    table = "\n".join(f"| {label} | " + " | ".join(f"{n}/20" for n in counts) + " |" for label, counts in zip(labels, matrix))
    details = []
    for label, row in zip(labels, rows):
        a = row["actions"]; s = row["states"]; pixels = row["policy_inputs"]
        details.append(f"- **{label}:** first action difference `[step, environment, action coordinate]`: `{a['first_unequal_index']}`; largest finite action difference `{a['max_absolute_finite_difference']:.9g}`. First state difference: `{s['first_unequal_index']}`. First policy-input image difference `[step, environment]`: `{pixels['first_unequal_step_env']}`. (`None` means no observed difference in this prefix.)")
    recorded = json.loads((ev / "recorded_video_audit.json").read_text())
    old_compute = json.loads((exp / "evidence/modal/replay-prefix-20261020-v1/replay_diagnostic/compute_estimate.json").read_text())
    new_compute = json.loads((ev / "compute_estimate.json").read_text())
    total_compute = old_compute["estimated_usd"] + new_compute["estimated_usd"]
    atomic_json(ev / "total_compute_estimate.json", {"kind": "requested_function_resource_proxy_not_invoice", "estimated_usd": total_compute,
        "v1": old_compute, "v2": new_compute})
    video_fig, video_ax = plt.subplots(figsize=(11, 4.5))
    changed_count = 0
    for row in recorded["rows"]:
        changed = row["old_success"] != row["new_success"]
        video_ax.plot(range(128), row["mean_absolute_rgb_difference_per_frame"],
            color="#0072b2" if changed else "#94a3b8", alpha=.9 if changed else .35,
            linewidth=1.4 if changed else .8, label=f"Changed outcome: start {row['environment'] + 1}" if changed else None,
            linestyle=["-", "--", ":"][changed_count % 3] if changed else "-")
        if changed: changed_count += 1
    video_ax.set_title("Historical recordings · first 128 decoded frames", loc="left", fontweight="bold", pad=12)
    video_ax.set_xlabel("Recorded frame index · zero based"); video_ax.set_ylabel("Mean absolute RGB difference · 0–255 units")
    video_ax.set_xlim(0,127); video_ax.set_ylim(bottom=0); video_ax.grid(alpha=.15)
    video_ax.legend(loc="best", fontsize=9)
    video_fig.text(.02,.015,"All 20 reference video pairs shown. Blue: the 3 starts whose task outcome changed; grey: unchanged outcomes.\nLossy MP4 differences do not prove raw-observation or action divergence. No new simulator rollouts.", fontsize=9,color="#475569")
    video_fig.tight_layout(rect=[0,.13,1,1]); video_figure = exp / "figures/replay_recorded_video_audit.png"
    video_fig.savefig(video_figure,dpi=160); plt.close(video_fig)
    report = f'''# Frozen-policy replay diagnostic

The previous unchanged policy scored 16/20 and then 13/20 under the same nominal
setup. This diagnostic examines the first 32 actions only. **It does not add or
replace any full-task score.** Historical scores and their uncertainty remain intact.

**Measured:** all six saved numeric trace files are identical through this prefix,
including actions, pre-action states, initial raw images and the recorded controller
and hidden arrays. Explicit seeds and deterministic GPU settings did not change
this prefix. **The 16/20 versus 13/20 discrepancy remains unexplained.**

![Measured repeat agreement and divergence]({figure.relative_to(exp)})

| Setting · two repeats | Restored state | Initial raw image | Initial controller | Hidden MuJoCo arrays | All 32 actions | All 32 states |
|---|---:|---:|---:|---:|---:|---:|
{table}

Each count is environments identical across the two repeats, out of the same twenty
starts. “All 32” requires equality at every recorded index, not just the first.
States are recorded immediately before each action: initial state through the state
before action index 31. The state after the final action is not in this trace.
Controller and hidden-array columns cover the fields declared in the sidecar;
they are not a claim to serialize every internal simulator variable. State curves
combine native state components with different units and are diagnostic magnitudes.

{chr(10).join(details)}

## Existing historical recordings

![Read-only video comparison]({video_figure.relative_to(exp)})

The first 128 decoded frames were compared for all twenty old/current reference
video pairs, after verifying all forty original MP4 hashes. This is a read-only
comparison of existing evidence. MP4 is lossy: differences can reflect compression
and future-frame context as well as scene changes. These curves do not identify a
raw-state divergence or a causal mechanism. See [all frame-level measurements]({ev.relative_to(exp)}/recorded_video_audit.json).

## What was controlled

Current setup preserves the original unseeded simulator behavior. Explicit seeds fix
Python, NumPy and Torch process RNGs; assign constructor seeds 71000+i to robosuite's
private RNG; and seed global NumPy/Python immediately before environment reset.
The third setting additionally enables strict deterministic Torch algorithms and
CuDNN settings. Every policy uses the existing flow seed 70007. These are bundled
engineering interventions, not an isolated estimate of each RNG source's effect.

The checkpoint bytes, twenty-start order, scene-image policy, native action units,
success predicate and protected source files remain unchanged. The diagnostic caps
World execution to 32 actions and disables videos. Initial raw simulator images are
read separately from initial policy images: the latter are supplied by the dataset
in this evaluator. Instrumentation reads values without advancing physics or updating
controllers; all six runs use the same instrumentation.

The original P policy already saw these demonstrations. The sealed fifty-episode
partition is untouched. There was no training, policy selection, retry of valid runs,
or final four-arm study. Six prefix runs represent 120 short trajectories on twenty
unique starts, not 120 independent tasks or complete task attempts.

## Preserved engineering failure and continuation

V1 completed both current-setup repeats, then the first seeded process failed before
any actions because ToolHang rejects a seed keyword. Its error, sources and two valid
prefixes are retained. V2 seeds the supported MujocoEnv base constructor through the
sidecar, asserts each actual constructor seed, and runs only the four unfinished
prefixes. No valid current-setup trajectory was rerun to choose a preferred result.
The base-seeding adapter has a regression test for the restricted task signature.

Combined V1/V2 requested-function compute proxy: **${total_compute:.2f}**, not an
invoice. The initial compatibility failure is included, not hidden in the budget.

## Interpretation limits and next step

The current-setup repeats matched through the 32-action prefix. Their private
simulator RNG states differed in all twenty environments, while the recorded initial
state, controller fields, hidden arrays and images matched. Therefore unseeded RNG
state alone did not produce a divergence in this measured prefix. Do not describe
the seed adapter as a demonstrated fix for the historical success discrepancy.

[Cross-setting numeric comparisons]({ev.relative_to(exp)}/cross_setting_comparison.json)
also compare the existing first seeded and deterministic traces with current-setup
repeat 0; they introduce no additional simulator attempts.

Use these measurements to locate the first divergence. A seeded prefix that agrees
is evidence for that prefix in these containers, not full-task determinism or
proof that RNGs caused the historical three outcome flips. Full-trajectory replay
and one-variable interventions are separate follow-up experiments. Do not begin
larger fine-tuning or revise old success comparisons on the strength of this check.

Each repeat pair ran within one container. The runtime repair used a second Modal
container for the remaining settings; no GPU UUID was collected, so distinct physical
GPU coverage is unknown. The original worker summary's “one device/container” limit
is interpreted per repeat pair; it is not a claim that all six processes shared one
container. See [scope clarification]({ev.relative_to(exp)}/scope_clarification.json).

## Evidence

- [Declared diagnostic scope](REPLAY_DIAGNOSTIC_RUN.md), [raw compact measurements]({ev.relative_to(exp)}/summary.json),
  [protected-source verification]({ev.relative_to(exp)}/protected_source_verification.json).
- Original checkpoint SHA-256: `{json.loads((ev / 'native_0/outcome.json').read_text())['checkpoint_sha256']}`.
- Numeric traces: Modal Volume `lewam-rich-supervision-storage`,
  `/results/rich_supervision/modal/{args.run_id}/replay_diagnostic/*/traces.npz`.
  Their hashes and sizes are in [persistent artifacts]({ev.relative_to(exp)}/persistent_artifacts.json).
- [Combined measured compute proxy]({ev.relative_to(exp)}/total_compute_estimate.json), not an invoice;
  image-build/storage/egress excluded. RLM jobs, files, volumes and ledgers stay separate.
'''
    assert len({metadata["sha256"] for metadata in persistent.values()}) == 1
    atomic_json(ev / "scope_clarification.json", {"scope": "Each repeat pair shares a container; V1 native pair and V2 remaining pairs used two Modal containers. Distinct physical GPU coverage is unknown (no UUID recorded).",
        "native_container": "ta-01M5CFMY14580M01DS4EXE54ER", "remaining_container": "ta-01M5CFXWF0PB49NACRKT8YWQJR",
        "native_reused_without_rerunning": True, "all_six_numeric_traces_byte_identical": True,
        "trace_sha256": next(iter(persistent.values()))["sha256"], "historical_cause": "unresolved"})
    target = exp / "REPLAY_DIAGNOSTIC_REPORT.md"; target.write_text(report)
    atomic_json(ev / "report_build.json", {"status": "passed", "created_at": utc_now(), "rows": rows,
        "report_sha256": file_sha256(target), "figure_sha256": file_sha256(figure), "video_figure_sha256": file_sha256(video_figure), "renderer_sha256": file_sha256(Path(__file__)),
        "numeric_traces_sha_verified": len(persistent), "all_six_checkpoint_manifest_and_native_sources_match": True, "cross_settings": cross_settings, "local_bulk_directory": str(bulk), "task_success_benchmark": False})
    print(json.dumps({"report": str(target), "rows": rows}, indent=2))


if __name__ == "__main__": main()
