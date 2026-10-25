"""Recompute saved development action divergence without new policy execution."""
from collections import defaultdict
from pathlib import Path
import json
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import numpy as np

from lewam.rich_supervision.provenance import atomic_json, file_sha256, utc_now
from lewam.rich_supervision.rss_fitting import DEVELOPMENT_NOISE
from lewam.rich_supervision.rss_mechanism import (
    RUN_ID, action_rms_differences, first_sustained_divergence, outcome_group,
)


def load_case(root, key, passes, noise):
    case = f"development_{key}_p{passes}_n{noise}"
    directory = root / case
    outcome = json.loads((directory / "outcome.json").read_text())
    noise_rows = json.loads((directory / "noise_trace.json").read_text())
    noise_by_episode = defaultdict(dict)
    for row in noise_rows:
        noise_by_episode[row["episode_id"]][row["replan"]] = row["noise_sha256"]
    traces = {}
    for record in outcome["records"]:
        path = directory / f"{record['episode_id']}.npz"
        assert file_sha256(path) == record["trace_sha256"]
        with np.load(path) as trace:
            assert bool(trace["success"].any()) == record["success"]
            assert len(trace["actions"]) == record["steps"]
            traces[record["episode_id"]] = {k: np.asarray(trace[k]) for k in trace.files}
    return outcome, traces, noise_by_episode


def compare(root, stats, candidate, passes):
    rows = []
    curves = defaultdict(list)
    for noise in DEVELOPMENT_NOISE:
        frozen, left, left_noise = load_case(root, "frozen", 0, noise)
        tuned, right, right_noise = load_case(root, candidate, passes, noise)
        assert [r["episode_id"] for r in frozen["records"]] == [r["episode_id"] for r in tuned["records"]]
        for f, c in zip(frozen["records"], tuned["records"]):
            episode = f["episode_id"]
            assert f["initial"] == c["initial"]
            shared_replans = set(left_noise[episode]) & set(right_noise[episode])
            assert all(left_noise[episode][r] == right_noise[episode][r] for r in shared_replans)
            raw_left, raw_right = left[episode]["actions"], right[episode]["actions"]
            a = (raw_left - stats["action_mean"]) / stats["action_std"]
            b = (raw_right - stats["action_mean"]) / stats["action_std"]
            differences = action_rms_differences(a, b)
            steps = min(len(a), len(b))
            per_dimension = np.mean(np.abs(a[:steps] - b[:steps]), axis=0)
            group = outcome_group(f["success"], c["success"])
            row = {"episode_id": episode, "noise_seed": noise, "candidate": candidate,
                "frozen_success": f["success"], "candidate_success": c["success"], "outcome_group": group,
                "frozen_steps": len(a), "candidate_steps": len(b), "shared_steps": steps,
                "mean_action_rms_difference": float(np.mean(differences)),
                "max_action_rms_difference": float(np.max(differences)),
                "per_dimension_mean_absolute_difference": per_dimension.tolist(),
                "first_sustained_divergence": {str(threshold): first_sustained_divergence(a, b, threshold=threshold)
                    for threshold in (.05, .10, .20)},
                "verified_shared_noise_replans": len(shared_replans),
                "stage": "pending_saved_state_reconstruction"}
            rows.append(row)
            curves[group].append(differences)
    return rows, curves


def grouped_summary(rows):
    result = {}
    for group in ("frozen_only", "candidate_only", "both_success", "both_fail"):
        selected = [r for r in rows if r["outcome_group"] == group]
        if not selected:
            continue
        primary = [r["first_sustained_divergence"]["0.1"] for r in selected]
        result[group] = {"attempts": len(selected),
            "mean_action_rms_difference": float(np.mean([r["mean_action_rms_difference"] for r in selected])),
            "primary_divergence_detected": sum(x is not None for x in primary),
            "median_primary_divergence_step": float(np.median([x for x in primary if x is not None])) if any(x is not None for x in primary) else None}
    return result


def main():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    root = ROOT.parent / "artifacts/rss_mechanism/development"
    stats = json.loads((ROOT.parent / "artifacts/rss_mechanism/action_statistics.json").read_text())
    rows, curves = compare(root, stats, "D_s7_w5", 5)
    ordinary_rows, _ = compare(root, stats, "ordinary_s7_w0", 5)
    assert len(rows) == len(ordinary_rows) == 60
    evidence = ROOT / "experiments/rich_supervision/evidence/modal" / RUN_ID
    download = ROOT.parent / "artifacts/rss_mechanism/development_download.json"
    receipt = {"status": "development_divergence_complete_stages_pending", "created_at": utc_now(),
        "run_id": RUN_ID, "new_policy_rollouts": 0, "new_simulator_actions": 0,
        "scope": "Saved development only; no confirmation or TEST inputs",
        "primary_comparison": "D_s7_w5 pass5 minus frozen", "attempts": len(rows),
        "normalization_sha256": file_sha256(ROOT.parent / "artifacts/rss_mechanism/action_statistics.json"),
        "download_sha256": file_sha256(download), "records": rows,
        "groups": grouped_summary(rows),
        "ordinary_context": {"groups": grouped_summary(ordinary_rows),
            "mean_action_rms_difference": float(np.mean([r["mean_action_rms_difference"] for r in ordinary_rows]))},
        "limitations": ["Divergence thresholds are descriptive, not causal or physical-success thresholds.",
            "Shared noise is verified by episode/replan; later replans can differ after behavior changes.",
            "Task stages await saved-state reconstruction; no stage is inferred from outcome alone."]}
    atomic_json(evidence / "divergence.json", receipt)

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.8), layout="constrained")
    labels = ["Frozen only", "D only", "Both succeed", "Both fail"]
    keys = ["frozen_only", "candidate_only", "both_success", "both_fail"]
    counts = [sum(r["outcome_group"] == key for r in rows) for key in keys]
    axes[0].bar(labels, counts, color=["#c46a32", "#176f9b", "#777777", "#333333"])
    axes[0].set(title="60 paired development attempts", ylabel="Attempts", ylim=(0, max(counts) + 5))
    for i, value in enumerate(counts):
        axes[0].text(i, value + .4, str(value), ha="center")
    for key, label, color in zip(keys, labels, ["#c46a32", "#176f9b", "#777777", "#333333"]):
        values = [r["first_sustained_divergence"]["0.1"] for r in rows if r["outcome_group"] == key and r["first_sustained_divergence"]["0.1"] is not None]
        if values:
            axes[1].scatter(np.full(len(values), labels.index(label)), values, alpha=.65, s=24, color=color, label=label)
    axes[1].set(title="First sustained action divergence", ylabel="Executed step", xticks=range(4), xticklabels=labels)
    dimensions = np.asarray([r["per_dimension_mean_absolute_difference"] for r in rows if r["outcome_group"] == "frozen_only"])
    if len(dimensions):
        mean = dimensions.mean(0)
        axes[2].bar(["x", "y", "z", "rx", "ry", "rz", "grip"], mean, color="#c46a32")
        axes[2].set(title="Lost frozen successes: action difference", ylabel="Mean absolute normalized difference")
    for axis in axes:
        axis.spines[["top", "right"]].set_visible(False)
        axis.tick_params(axis="x", labelsize=8)
    fig.suptitle("Saved development traces; associations are not causal attribution", fontsize=13)
    figures = ROOT / "experiments/rich_supervision/figures"
    figures.mkdir(exist_ok=True)
    fig.savefig(figures / "rss_mechanism_divergence.png", dpi=170)
    fig.savefig(figures / "rss_mechanism_divergence.svg")
    plt.close(fig)
    print(json.dumps({"status": receipt["status"], "attempts": len(rows), "groups": receipt["groups"]}), flush=True)


if __name__ == "__main__":
    main()
