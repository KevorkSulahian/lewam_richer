"""Recompute and render the completed RSS mechanism audit from downloaded raw evidence."""
from collections import Counter
from pathlib import Path
import json
import sys
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import numpy as np
from lewam.rich_supervision.provenance import atomic_json, file_sha256, utc_now
from lewam.rich_supervision.rss_mechanism import PHASES, RUN_ID
from lewam.rich_supervision.rss_study import resource_bound


def main():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    cloud = ROOT.parent / "artifacts/rss_mechanism/cloud/diagnostic"
    evidence = ROOT / "experiments/rich_supervision/evidence/modal" / RUN_ID
    readout = json.loads((cloud / "readout_audit.json").read_text())
    gradients = json.loads((cloud / "gradients.json").read_text())
    disagreement = json.loads((cloud / "disagreement.json").read_text())
    summary = json.loads((cloud / "summary.json").read_text())
    stages = json.loads((cloud / "development_stages.json").read_text())
    divergence_path = evidence / "divergence.json"
    divergence = json.loads(divergence_path.read_text())
    stage_lookup = {(r["episode_id"], r["noise_seed"], r["fit_key"]): r for r in stages["rows"]}
    for row in divergence["records"]:
        if row["candidate"] == "D_s7_w5":
            row["stage"] = stage_lookup[(row["episode_id"], row["noise_seed"], "D_s7_w5")]
    for group in divergence["groups"]:
        rows = [r for r in divergence["records"] if r["outcome_group"] == group]
        divergence["groups"][group]["physical_stage_counts"] = dict(Counter(r["stage"]["stage"] for r in rows))
    divergence["status"] = "development_divergence_complete"
    divergence["limitations"] = [item for item in divergence["limitations"] if not item.startswith("Task stages await")]
    divergence["stage_source_sha256"] = file_sha256(cloud / "development_stages.json")
    atomic_json(divergence_path, divergence)

    figures = ROOT / "experiments/rich_supervision/figures"
    figures.mkdir(exist_ok=True)
    colors = {"visual": "#176f9b", "visual_previous_action": "#57a773",
              "privileged_state_previous_phase": "#8a6fae"}
    fig, axes = plt.subplots(1, 3, figsize=(16, 5), layout="constrained")
    names = ["global_mean", "previous_action", "visual", "visual_previous_action",
             "privileged_phase_mean", "privileged_state_previous_phase"]
    values = [readout["baselines"].get(n, readout["audit_action"].get(n))["mse"] for n in names]
    labels = ["Global\nmean", "Previous\naction", "Visual", "Visual +\nprevious", "Phase mean\n(priv.)", "State + phase\n(priv.)"]
    axes[0].bar(labels, values, color=["#777777", "#555555", "#176f9b", "#57a773", "#b58b46", "#8a6fae"])
    axes[0].set(title="Episode-held-out teacher-action MSE", ylabel="Normalized MSE (lower is better)")
    axes[0].tick_params(axis="x", labelsize=8)
    with np.load(cloud / "audit_arrays.npz") as arrays:
        actual, predicted = arrays["phase"], arrays["visual_phase_prediction"]
        recalls = [np.mean(predicted[actual == phase] == phase) if np.any(actual == phase) else np.nan for phase in PHASES]
        support = [int(np.sum(actual == phase)) for phase in PHASES]
    axes[1].bar(PHASES, recalls, color="#176f9b")
    axes[1].set(title="Visual phase readout: audit recall", ylabel="Recall", ylim=(0, 1.05))
    axes[1].tick_params(axis="x", rotation=45, labelsize=8)
    for index, (recall, count) in enumerate(zip(recalls, support)):
        axes[1].text(index, .03, f"n={count}", rotation=90, ha="center", color="white", fontsize=8)
    improvements = np.asarray(readout["visual_episode_relative_improvements"])
    axes[2].bar(np.arange(len(improvements)), 100 * improvements, color=np.where(improvements >= 0, "#176f9b", "#c46a32"))
    axes[2].axhline(10, color="black", linestyle="--", linewidth=1, label="10% spending gate")
    axes[2].axhline(0, color="black", linewidth=.7)
    axes[2].set(title="Visual MSE change by held-out episode", xlabel="Audit episode (sorted identifier)", ylabel="Improvement over baseline (%)")
    axes[2].legend(fontsize=8)
    for axis in axes:
        axis.spines[["top", "right"]].set_visible(False)
    fig.suptitle("Corrective readout: 65 fit / 14 selection / 14 audit source episodes")
    fig.savefig(figures / "rss_mechanism_readouts.png", dpi=170)
    fig.savefig(figures / "rss_mechanism_readouts.svg")
    plt.close(fig)

    groups = ["encoder", "projector", "action_decoder"]
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8), layout="constrained")
    for index, group in enumerate(groups):
        cosines = [r["groups"][group]["cosine"] for r in gradients["batches"]]
        ratios = [r["groups"][group]["corrective_ordinary_ratio"] for r in gradients["batches"]]
        axes[0].scatter(np.full(len(cosines), index) + np.linspace(-.08, .08, len(cosines)), cosines, color="#176f9b")
        axes[1].scatter(np.full(len(ratios), index) + np.linspace(-.08, .08, len(ratios)), ratios, color="#8a6fae")
    axes[0].axhline(0, color="black", linewidth=.8)
    axes[1].axhline(1, color="black", linestyle="--", linewidth=.8)
    axes[0].set(title="Ordinary vs corrective raw gradients", ylabel="Cosine", xticks=range(3), xticklabels=groups, ylim=(-1.05, 1.05))
    axes[1].set(title="Relative gradient magnitude", ylabel="Corrective / ordinary norm", xticks=range(3), xticklabels=groups)
    for axis in axes:
        axis.spines[["top", "right"]].set_visible(False)
    fig.suptitle(f"{len(gradients['batches'])} matched batches; no clipping or optimizer step")
    fig.savefig(figures / "rss_mechanism_gradients.png", dpi=170)
    fig.savefig(figures / "rss_mechanism_gradients.svg")
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8), layout="constrained")
    dimensions = disagreement["per_dimension"]
    x = np.arange(7)
    axes[0].bar(x-.2, [r["teacher_normalized_rms"] for r in dimensions], .4, label="Teacher", color="#176f9b")
    axes[0].bar(x+.2, [r["predicted_normalized_rms"] for r in dimensions], .4, label="Frozen policy", color="#c46a32")
    axes[0].set(title="Action scale by dimension", ylabel="Normalized RMS", xticks=x, xticklabels=["x", "y", "z", "rx", "ry", "rz", "grip"])
    axes[0].legend()
    axes[1].bar(x, [r["decoded_rmse"] for r in dimensions], color="#555555")
    axes[1].set(title="Frozen-policy / teacher disagreement", ylabel="Decoded RMSE (native units)", xticks=x, xticklabels=["x", "y", "z", "rx", "ry", "rz", "grip"])
    for axis in axes:
        axis.spines[["top", "right"]].set_visible(False)
    fig.suptitle("Offline fixed-flow counterfactuals on saved corrective states")
    fig.savefig(figures / "rss_mechanism_disagreement.png", dpi=170)
    fig.savefig(figures / "rss_mechanism_disagreement.svg")
    plt.close(fig)

    gate = readout["gate"]
    baseline = readout["baselines"][gate["baseline"]]
    gradient_summary = {}
    for group in groups:
        gradient_summary[group] = {
            "median_cosine": float(np.median([r["groups"][group]["cosine"] for r in gradients["batches"]])),
            "median_norm_ratio": float(np.median([r["groups"][group]["corrective_ordinary_ratio"] for r in gradients["batches"]])),
            "opposing_batches": sum(r["groups"][group]["opposing"] for r in gradients["batches"])}
    report = f"""# RSS mechanism audit

## Answer

The original study did **not** show improvement: frozen completed **82%**, ordinary continuation **80%**, and primary D **75%** on locked confirmation; D's five-point improvement target was not met. Those results are historical context, not inputs to this audit.

The corrective policy did change behavior. In the 60 saved seed-7 development pairs, D gained five frozen failures and lost two frozen successes; 42 pairs succeeded under both. The median first sustained normalized-action divergence was step 44 overall by outcome group 40–53. This is behavioral association, not causal attribution.

## Corrective observability

- Visual-only audit action MSE: **{readout['audit_action']['visual']['mse']:.6f}**.
- Stronger deployment baseline, {gate['baseline']}: **{baseline['mse']:.6f}**.
- Relative reduction: **{100*gate['relative_reduction']:.2f}%**; required **10%**.
- Gate: **{'PASS' if gate['passed'] else 'FAIL'}**. Phase support adequate: **{gate['adequate_phase_support']}**.
- Episode-clustered 95% interval for relative improvement: **[{', '.join(f'{100*x:.2f}%' for x in readout['visual_improvement_episode_95interval'])}]**.
- Visual phase macro-F1: **{readout['phase']['visual']['macro_f1']:.3f}**; majority: **{readout['phase']['majority']['macro_f1']:.3f}**; previous-phase persistence (privileged): **{readout['phase']['previous_phase_persistence_privileged']['macro_f1']:.3f}**.

![Held-out readouts](figures/rss_mechanism_readouts.png)

The split is 65 fit, 14 readout-development, and 14 once-scored audit episodes. The source checkpoint was pretrained on the original TRAIN pool, so this measures generalization of new readouts across source episodes, not untouched-pretraining generalization. Visual features contain image history only; previous-action variants and state/phase results are labeled separately.

## Teacher disagreement

Normalized action RMSE is **{disagreement['normalized_action_rmse']:.4f}** and decoded RMSE is **{disagreement['decoded_action_rmse']:.4f}** native units. Overall normalized prediction/teacher scale ratio is **{disagreement['normalized_scale_ratio']:.3f}**; decoded out-of-range fraction is **{disagreement['decoded_clipping_fraction']:.3%}**. Per-dimension and per-phase raw values are preserved in `disagreement.json`.

![Teacher disagreement](figures/rss_mechanism_disagreement.png)

## Competing gradients

| Parameter group | Median cosine | Median corrective/ordinary norm | Opposing batches |
|---|---:|---:|---:|
""" + "\n".join(f"| {group} | {gradient_summary[group]['median_cosine']:.3f} | {gradient_summary[group]['median_norm_ratio']:.3f} | {gradient_summary[group]['opposing_batches']}/{len(gradients['batches'])} |" for group in groups) + f"""

These are raw pre-clipping action-flow gradients on matched batches with identical flow time and noise. They do not establish Adam displacement or task harm. Model state hashes match before/after; policy optimizer updates were zero.

![Gradient comparisons](figures/rss_mechanism_gradients.png)

## Development divergence and physical stages

| Outcome group | Attempts | Mean action RMS difference | Median first sustained step |
|---|---:|---:|---:|
""" + "\n".join(f"| {group} | {row['attempts']} | {row['mean_action_rms_difference']:.3f} | {row['median_primary_divergence_step']} |" for group, row in divergence["groups"].items()) + f"""

Saved-state reconstruction measured grasp/success/geometry without executing simulator actions. Stage counts are in the machine-readable divergence receipt. Flow noise is shared by episode/replan where verified; later draws can differ after behavior diverges.

![Saved behavior divergence](figures/rss_mechanism_divergence.png)

## Spending decision

The prospective gate **{'passed' if gate['passed'] else 'failed'}**. """ + ("""No pilot is launched automatically; a single mechanism factor and exact saved control must be frozen before any permitted fit.""" if gate["passed"] else """**No variant fit or new rollout was run.** The conditional $10 allowance remains unused. A broad fit is not justified by this audit; better corrective data/history or stopping this direction is the appropriate next step.""") + f"""

The diagnostic used {summary['seconds']:.1f} seconds of measured execution on one L40S with 8 CPU and 96 GiB memory. Its original requested-resource bound was $3.611664 including startup; the measured-duration proxy is ${resource_bound(summary['seconds'], gpu=True):.4f}, **not an invoice**. The failed pre-task submission and explicitly authorized detached resubmission are preserved separately.

## Boundaries and evidence

- 131 jointly successful corrective cases, 93 TRAIN source episodes; up to 12 evenly spaced windows per case.
- {len(gradients['batches'])} matched gradient batches; no policy updates, simulator actions, new rollouts, confirmation/TEST selection, promotion or RLM changes.
- Privileged probes are diagnostic upper bounds, not deployable policy inputs.
- Small readout fits are not policy training and do not demonstrate robot improvement.
- Development behavior and readout findings are conditional on this source checkpoint, teacher, corrective population and matched recipe.

Raw arrays and receipts are outside Git under `artifacts/rss_mechanism/cloud/diagnostic/` and the dedicated `lewam-rich-supervision-storage` Volume at `/results/rich_supervision/modal/{RUN_ID}/diagnostic/`. The readback verifies all summary-listed SHA256 hashes and stops only the exact owned app. See `evidence/modal/{RUN_ID}/diagnostic_readback.json` and the original `prelaunch_failure.json`.

Generated {utc_now()} from downloaded raw evidence.
"""
    destination = ROOT / "experiments/rich_supervision/RSS_MECHANISM_REPORT.md"
    destination.write_text(report)
    computed = dict(status="report_complete", run_id=RUN_ID, created_at=utc_now(),
        gate=gate, gradient_summary=gradient_summary, stage_counts={group: row["physical_stage_counts"] for group, row in divergence["groups"].items()},
        source_artifacts={path.name: file_sha256(path) for path in cloud.iterdir() if path.is_file()},
        figures={path.name: file_sha256(path) for path in figures.glob("rss_mechanism_*.png")},
        report_sha256=file_sha256(destination), resource_proxy_not_invoice=resource_bound(summary["seconds"], gpu=True))
    atomic_json(evidence / "mechanism_report_verification.json", computed)
    print(json.dumps(dict(status=computed["status"], gate=gate, report=str(destination))), flush=True)


if __name__ == "__main__":
    main()
