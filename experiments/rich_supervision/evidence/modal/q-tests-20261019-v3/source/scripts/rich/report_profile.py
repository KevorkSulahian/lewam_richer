"""Export reproducible research figures and a Markdown profile report."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from lewam.rich_supervision.profiling import assess_host_memory, distribution, resource_forecast
from lewam.rich_supervision.provenance import atomic_json, file_sha256, utc_now


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--smoke-run", type=Path, required=True)
    args = parser.parse_args()
    run = args.run.resolve()
    profile_dir = run / "profile"
    read = lambda name: json.loads((profile_dir / name).read_text())
    profile, timings = read("profile.json"), read("batch_timings.json")
    checkpoints, telemetry = read("checkpoint_timings.json"), read("telemetry.json")
    assert profile["status"] == "passed" and profile["synthetic"] is False
    command = read("tc_profile_command.json")
    commit = read("final_volume_commit.json")["elapsed_seconds"]
    eval_command = json.loads((args.smoke_run / "smoke/tc_evaluation_smoke_command.json").read_text())
    samples = {r["mode"]: r["samples"] for r in profile["loaders"]}
    seconds_by_name = {}
    for record in checkpoints["saves"]:
        seconds_by_name.setdefault(record["name"], []).append(record["elapsed_seconds"])
    file_save_seconds = sum(distribution(values)["mean"] for values in seconds_by_name.values())
    measured_saves = sum(r["elapsed_seconds"] for r in checkpoints["saves"])
    measured_batches = sum(r["total_seconds"] for r in timings["records"])
    # One startup allowance absorbs import, frame check, model/loader startup,
    # cold compute, and process teardown observed in this diagnostic command.
    cold_excess = sum(max(0, r["total_seconds"] - profile["batches"][r["mode"]]["total_seconds"]["mean"])
                      for r in timings["records"] if r["batch_index"] < 16)
    startup = max(0, command["elapsed_seconds"] - measured_batches - measured_saves) + cold_excess
    rates = {"L4_per_second": .000222, "cpu_per_core_second": .0000131,
             "ram_per_GiB_second": .00000222}
    hourly = 3600 * (rates["L4_per_second"] + 4 * rates["cpu_per_core_second"] + 32 * rates["ram_per_GiB_second"])
    forecast = resource_forecast(profile["batches"], train_samples=samples["train"],
        validation_samples=samples["validation"], batch_size=64,
        checkpoint_seconds_per_epoch=file_save_seconds + commit, startup_seconds=startup,
        evaluation_seconds_per_episode=eval_command["elapsed_seconds"] / 2, hourly_rate=hourly)
    forecast.update(created_at=utc_now(), run_id=profile["run_id"], rates=rates,
        rates_source="https://modal.com/pricing", rates_checked_date="2026-10-18",
        requested_resources={"gpu": "L4", "cpu_physical_cores": 4, "host_memory_GiB": 32},
        checkpoint_assumption="Mean time for each checkpoint filename plus one measured final Volume commit per epoch; assumes best improves every epoch. Final commit followed periodic commits, so flush overhead remains approximate.",
        startup_assumption="Command residual plus positive excess of excluded warmup latencies over steady means; excludes Modal image build and function initialization.",
        evidence_sha256={name: file_sha256(profile_dir / name) for name in (
            "profile.json", "batch_timings.json", "checkpoint_timings.json", "telemetry.json", "tc_profile_command.json")})
    memory_assessment = assess_host_memory(telemetry["samples"], 32 * 1024**3)
    forecast["host_memory_assessment"] = memory_assessment
    if memory_assessment["status"] != "sampled_workload_only":
        forecast["limitations"].append("Actual container RAM peak unavailable; procfs PSS proxy failed consistency checks. Keep tested 32 GiB allocation; do not infer host-memory headroom.")
    atomic_json(run / "resource_forecast.json", forecast)

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import FuncFormatter

    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 11,
                         "axes.spines.top": False, "axes.spines.right": False,
                         "axes.labelcolor": "#334155", "text.color": "#0f172a",
                         "savefig.facecolor": "white", "axes.titleweight": "bold"})
    output = args.output_dir.resolve()
    figures = output / "figures"
    figures.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8), layout="constrained")
    colors = {"train": "#2563eb", "validation": "#b45309"}
    for axis, mode in zip(axes, ("train", "validation")):
        rows = [r for r in timings["records"] if r["mode"] == mode and r["batch_index"] >= 16]
        per_epoch = profile["loaders"][0]["batches"]
        xs = [(r["epoch"] - 1) * per_epoch + r["batch_index"] + 1 for r in rows]
        axis.scatter(xs, [r["total_seconds"] * 1000 for r in rows], s=15,
                     color=colors[mode], alpha=.75, label="Compute + loader wait")
        mean = profile["batches"][mode]["total_seconds"]["mean"] * 1000
        axis.axhline(mean, color="#334155", linestyle="--", linewidth=1.2,
                     label=f"Mean {mean:.1f} ms")
        axis.set(title=f"{mode.capitalize()}: {len(rows)} steady batches", xlabel="Batch number across two epochs",
                 ylabel="Batch latency (ms)", ylim=(0, None))
        axis.grid(axis="y", color="#e2e8f0", linewidth=.7)
        axis.set_axisbelow(True)
        axis.legend(loc="lower right", frameon=False, fontsize=9)
    # Common scale makes train/validation magnitudes comparable.
    max_y = max(axis.get_ylim()[1] for axis in axes)
    for axis in axes:
        axis.set_ylim(0, max_y)
    fig.suptitle("TC throughput on NVIDIA L4 · batch 64 · fp32", fontsize=15)
    fig.supxlabel("First 16 batches of each epoch/phase excluded; CUDA synchronization enabled", fontsize=10)
    for suffix in ("png", "svg"):
        fig.savefig(figures / f"tc_profile_latency.{suffix}", dpi=160)
    plt.close(fig)

    fig, axis = plt.subplots(figsize=(11, 5), layout="constrained")
    scenarios = forecast["scenarios"]
    labels = [r["scenario"].capitalize() for r in scenarios]
    left = [0.] * len(scenarios)
    components = [("training_seconds", "Training", "#2563eb"),
                  ("validation_seconds", "Validation", "#d97706"),
                  ("checkpoint_seconds", "Checkpoints", "#6b7280"),
                  ("evaluation_seconds", "50 rollouts", "#6b7b31"),
                  ("startup_seconds", "Startup allowance", "#cbd5e1")]
    for key, label, color in components:
        values = [r[key] / 3600 for r in scenarios]
        axis.barh(labels, values, left=left, color=color, label=label, height=.55)
        left = [a + b for a, b in zip(left, values)]
    extra = [r["total_hours_with_contingency"] - base for r, base in zip(scenarios, left)]
    axis.barh(labels, extra, left=left, facecolor="white", edgecolor="#334155", hatch="///",
              linewidth=.8, label="Contingency")
    max_hours = max(r["total_hours_with_contingency"] for r in scenarios)
    for index, row in enumerate(scenarios):
        axis.text(row["total_hours_with_contingency"] + max_hours * .015, index,
                  f"{row['total_hours_with_contingency']:.1f} h / ${row['requested_resource_cost_usd']:.2f}", va="center", fontsize=11)
    axis.set(xlabel="Requested L4 worker time (hours)", xlim=(0, max_hours * 1.32),
             title="120-epoch TC baseline + 50 rollout planning scenarios")
    axis.invert_yaxis()
    axis.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
    axis.legend(loc="upper left", bbox_to_anchor=(0, -.19), ncol=3, frameon=False, fontsize=10)
    axis.grid(axis="x", color="#e2e8f0", linewidth=.7)
    axis.set_axisbelow(True)
    fig.supxlabel("Empirical p10 / mean / p90 batch times; 0% / 15% / 30% contingency. Scenarios are not confidence intervals.", fontsize=9)
    for suffix in ("png", "svg"):
        fig.savefig(figures / f"tc_baseline_forecast.{suffix}", dpi=160)
    plt.close(fig)

    def rel(path):
        import os
        return os.path.relpath(path, output)

    training, validation = profile["batches"]["train"], profile["batches"]["validation"]
    gpu_samples = [r["gpu_util_percent"] for r in telemetry["samples"] if "gpu_util_percent" in r]
    raw_host = memory_assessment.get("raw_max_process_tree_pss_bytes")
    host_peak = f"{raw_host/1024**3:.2f} GiB (sampled workload only)" if memory_assessment["status"] == "sampled_workload_only" else "Unavailable: procfs proxy failed consistency check"
    report = f'''# TC throughput and resource forecast

Run `{profile["run_id"]}` completed {training["observed_total_batches"]} training updates
and {validation["observed_total_batches"]} validation batches on a single NVIDIA L4.
All recorded losses were finite. Excluding 16 warmup batches per epoch and phase
leaves {training["total_seconds"]["count"]} steady training measurements.
This is a throughput diagnostic; full baseline reproduction remains pending.

![Measured per-batch training and validation latency](figures/tc_profile_latency.png)

| Measured quantity | Result |
|---|---:|
| Training mean / median / p90 | {training["total_seconds"]["mean"]*1000:.1f} / {training["total_seconds"]["median"]*1000:.1f} / {training["total_seconds"]["p90"]*1000:.1f} ms |
| Validation mean / median / p90 | {validation["total_seconds"]["mean"]*1000:.1f} / {validation["total_seconds"]["median"]*1000:.1f} / {validation["total_seconds"]["p90"]*1000:.1f} ms |
| Training mean loader wait | {training["data_wait_seconds"]["mean"]*1000:.2f} ms |
| Training steady throughput | {64/training["total_seconds"]["mean"]:.1f} samples/s |
| CUDA peak allocated / reserved | {telemetry["cuda_peak_allocated_bytes"]/1024**3:.2f} / {telemetry["cuda_peak_reserved_bytes"]/1024**3:.2f} GiB |
| Host RAM | {host_peak} |
| Mean sampled GPU utilization | {sum(gpu_samples)/len(gpu_samples) if gpu_samples else float('nan'):.1f}% |
| Checkpoint file writes per epoch allowance | {file_save_seconds:.2f} s |
| Measured final Volume commit | {commit:.2f} s |
| Profile command elapsed | {command["elapsed_seconds"]:.2f} s |

The CUDA wrapper preserves upstream model/loss math, random draws, and sample
selection. Synchronization adds diagnostic overhead. The short run caps both
train and validation at 128 batches per epoch, uses two epochs, and leaves the
upstream ten-epoch warmup setting intact. Four workers, prefetch two, and mmap
replace upstream storage/loader defaults. No rich supervision is enabled.

Container cgroup RAM counters were not exposed. The fallback reads process-tree
PSS fields from `/proc/PID/smaps`. In this runtime the reported PSS sum reached
{raw_host/1024**3 if raw_host else 0:.2f} GiB, above the configured 32 GiB worker allocation,
with PSS equal to RSS. That proxy fails a consistency check and is not used as
physical host RAM or a headroom estimate. Raw counters remain in telemetry;
`resource_forecast.json` records their assessment. The 32 GiB allocation passed
the bounded workload but is not a measured full-run peak guarantee. GPU
utilization is sampled every five seconds across training, validation, and startup.

## Full baseline planning

![Full baseline time and resource cost scenarios](figures/tc_baseline_forecast.png)

| Scenario | Worker hours incl. contingency | Requested compute cost |
|---|---:|---:|
'''
    for row in scenarios:
        report += f'| {row["scenario"].capitalize()} | {row["total_hours_with_contingency"]:.2f} | ${row["requested_resource_cost_usd"]:.2f} |\n'
    report += f'''
The calculation uses {samples["train"]:,} training and {samples["validation"]:,}
validation sample starts, {forecast["train_batches_per_epoch"]:,} and
{forecast["validation_batches_per_epoch"]:,} batches per epoch, respectively,
and {forecast["total_training_updates"]:,} optimizer updates across 120 epochs.
It includes one seed-42 evaluation block of 50 episodes. Evaluation timing comes
from the prior two-episode smoke, including its startup; trained policy horizons
can differ. Each scenario includes all three checkpoint writes every epoch and
an approximate commit allowance. Startup is derived from this command's residual
and cold-batch excess. Low/central/high use p10/mean/p90 batch timings plus
0%/15%/30% contingency; they are planning scenarios, not confidence intervals.

The requested worker is L4 + four physical CPU cores + 32 GiB host RAM, about
${hourly:.3f}/hour at [Modal resource prices](https://modal.com/pricing) checked
2026-10-18. Build/function initialization, persistent storage, egress, and
account-specific adjustments are excluded. This is not a bill or spending cap.

## Evidence and next run

- [Profile summary]({rel(profile_dir / "profile.json")}),
  [batch timings]({rel(profile_dir / "batch_timings.json")}),
  [telemetry]({rel(profile_dir / "telemetry.json")}),
  [checkpoint timings]({rel(profile_dir / "checkpoint_timings.json")}).
- [Bytewise HDF5/decompressed frame equality]({rel(profile_dir / "frame_equivalence.json")})
  checks every episode boundary plus 64 fixed random rows; it is a sampled
  equivalence check, not a second complete decode.
- [Forecast assumptions and arithmetic]({rel(run / "resource_forecast.json")})
  record the inputs and source hashes. SVG versions of both figures are in
  `figures/`, and `scripts/rich/report_profile.py` reproduces this report.

The full P seed-42 run should use the unchanged TC schedule: 120 epochs,
batch size 64, fp32, warmup ten epochs, unrestricted batches, and a fresh run
directory. Keep the profiled mmap/four-worker/prefetch-two resource settings.
Preserve the existing dependency/version warnings documented in
[BOOTSTRAP_REPORT.md](BOOTSTRAP_REPORT.md). A full training/evaluation result
is still required before marking G1 complete.
'''
    (output / "THROUGHPUT_REPORT.md").write_text(report)
    atomic_json(run / "report_build.json", {"created_at": utc_now(), "python": sys.version,
        "matplotlib": matplotlib.__version__, "renderer_sha256": file_sha256(Path(__file__)),
        "profile_summary_sha256": file_sha256(profile_dir / "profile.json"),
        "outputs": {str(path.relative_to(output)): file_sha256(path) for path in
                    [output / "THROUGHPUT_REPORT.md", *sorted(figures.glob("tc_*.png")), *sorted(figures.glob("tc_*.svg"))]}})
    print(json.dumps({"report": str(output / "THROUGHPUT_REPORT.md"), "forecast": forecast["scenarios"]}, indent=2))


if __name__ == "__main__":
    main()
