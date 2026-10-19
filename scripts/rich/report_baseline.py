"""Export the full P reference learning curves and native evaluation report."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from lewam.rich_supervision.provenance import atomic_json, file_sha256, utc_now
from lewam.rich_supervision.results import training_epochs


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--training-run", type=Path, required=True)
    parser.add_argument("--evaluation-run", type=Path)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    train = args.training_run.resolve() / "post_training_snapshot/baseline"
    output = args.output_dir.resolve()
    rows = training_epochs((train / "tc_training.log").read_text())
    command = json.loads((train / "tc_training_command.json").read_text())
    checkpoints = json.loads((train / "checkpoint_manifest.json").read_text())
    assert command["status"] == "passed" and command["returncode"] == 0
    best = min(rows, key=lambda row: row["validation_act"])
    evaluation = None
    if args.evaluation_run:
        eval_path = args.evaluation_run.resolve() / "baseline_eval/outcome.json"
        evaluation = json.loads(eval_path.read_text())
        assert evaluation["status"] == "passed" and evaluation["episodes"] == 50
        assert evaluation["checkpoint_sha256"] == checkpoints["lewam_best.pt"]["sha256"]
        assert evaluation["successes"] == sum(evaluation["episode_successes"])
        assert evaluation["success_rate"] == evaluation["successes"] / evaluation["episodes"]
        eval_command = json.loads((eval_path.parent / "tc_evaluation_command.json").read_text())
        assert eval_command["status"] == "passed" and eval_command["returncode"] == 0
    atomic_json(args.training_run / "training_results.json", {"status": "passed", "synthetic": False,
        "epochs": len(rows), "expected_updates": 160320, "training_elapsed_seconds": command["elapsed_seconds"],
        "best_epoch": best["epoch"], "best_validation_action_loss": best["validation_act"],
        "final_validation_action_loss": rows[-1]["validation_act"], "best_checkpoint": checkpoints["lewam_best.pt"],
        "evaluation": evaluation, "training_repeated_for_evaluation": False})
    csv_path = args.training_run / "training_curve.csv"
    with csv_path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 11,
        "axes.spines.top": False, "axes.spines.right": False, "axes.titleweight": "bold",
        "text.color": "#0f172a", "axes.labelcolor": "#334155", "savefig.facecolor": "white"})
    figures = output / "figures"
    figures.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(2, 2, figsize=(12, 8), layout="constrained")
    metrics = [("act", "Action objective", "Native loss"), ("state", "Latent dynamics objective", "Native latent MSE"),
               ("reg", "SIGReg objective (unweighted)", "Native regularizer loss"), ("zstd", "State-latent standard deviation", "Mean latent std")]
    epochs = [row["epoch"] for row in rows]
    for axis, (metric, title, ylabel) in zip(axes.flat, metrics):
        for prefix, label, color, linestyle in [("train", "Training", "#2563eb", "-"),
                                                ("validation", "Validation", "#b45309", "--")]:
            axis.plot(epochs, [row[f"{prefix}_{metric}"] for row in rows], label=label,
                      color=color, linestyle=linestyle, linewidth=1.7)
        if metric == "act":
            axis.scatter([best["epoch"]], [best["validation_act"]], color="#0f172a", s=30, zorder=4)
            axis.annotate(f"Best {best['validation_act']:.5f}\nepoch {best['epoch']}",
                xy=(best["epoch"], best["validation_act"]), xytext=(60, max(row["validation_act"] for row in rows)*.75),
                arrowprops={"arrowstyle": "->", "color": "#334155"}, fontsize=10)
        axis.set(title=title, xlabel="Epoch", ylabel=ylabel, xlim=(1, 120), ylim=(0, None))
        axis.set_xticks([1, 20, 40, 60, 80, 100, 120])
        axis.grid(color="#e2e8f0", linewidth=.7)
        axis.legend(frameon=False, fontsize=9)
    fig.suptitle("P baseline · seed 42 · 120 TC epochs · NVIDIA L4", fontsize=16)
    fig.supxlabel("Upstream sample-start split; validation shares source episodes with training. These objectives are not physical task success.", fontsize=10)
    for suffix in ("png", "svg"):
        fig.savefig(figures / f"baseline_p_learning_curves.{suffix}", dpi=160)
    plt.close(fig)

    outcome_text = "The initial worker was killed during evaluation (SIGKILL/137; probable host-memory exhaustion). The trained checkpoint is intact. Evaluation recovery is pending."
    if evaluation:
        successes, count = evaluation["successes"], evaluation["episodes"]
        fig, axis = plt.subplots(figsize=(9, 3.6), layout="constrained")
        axis.barh(["Native task outcomes"], [successes], color="#2563eb", label=f"Success: {successes}", height=.45)
        axis.barh(["Native task outcomes"], [count-successes], left=[successes], color="#cbd5e1", label=f"Failure: {count-successes}", height=.45)
        axis.set(xlim=(0, count), xlabel="Episodes", title=f"Tool Hang TC · {successes}/{count} successes ({successes/count:.0%})")
        axis.set_xticks([0, 10, 20, 30, 40, 50])
        axis.legend(loc="upper center", bbox_to_anchor=(.5, -.23), ncol=2, frameon=False)
        axis.grid(axis="x", color="#e2e8f0", linewidth=.7)
        axis.set_axisbelow(True)
        fig.supxlabel("One training seed and one 50-episode evaluation seed. P uses the released dataset; this is not held-out Q evaluation.", fontsize=9)
        for suffix in ("png", "svg"):
            fig.savefig(figures / f"baseline_p_control_success.{suffix}", dpi=160)
        plt.close(fig)
        outcome_text = f'''The recovered native TC evaluation completed **{count} episodes**, with
**{successes}/{count} successes ({successes/count:.1%})**, evaluation seed 42.

![Native Tool Hang task outcomes](figures/baseline_p_control_success.png)

The original L4/32 GiB worker was killed during 50-environment evaluation
(SIGKILL/137; probable host-memory exhaustion). The recovery used L40S / 96 GiB
host RAM / eight CPU cores. It kept the native 50-environment invocation,
checkpoint, seed, task-only success check, initialization draw, and per-episode
budgets unchanged. No training was repeated. Incomplete output from the first
attempt was archived on the Volume before recovery. Different GPU hardware can
produce floating-point variation; the evaluation resource adaptation is explicit.
'''
    def relative(path):
        import os
        return os.path.relpath(path, output)
    headline = f"Vanilla LeWAM TC achieved **{evaluation['success_rate']:.0%} native task success ({evaluation['successes']}/{evaluation['episodes']} episodes)** on Tool Hang, with training seed 42 and evaluation seed 42.\n\n" if evaluation else ""
    report = f'''# Full P baseline results

{headline}The seed-42 TC baseline completed **120 epochs / 160,320 expected optimizer updates**
in **{command['elapsed_seconds']/3600:.2f} hours**. The upstream model, loss code,
batch size 64, fp32 precision, ten-epoch warmup, and 120-epoch schedule were kept.
Mmap/four workers/prefetch two and local-to-Volume atomic checkpoint sync are
resource adaptations. Full training was performed once.

![Full training and validation curves](figures/baseline_p_learning_curves.png)

| Training measure | Observed value |
|---|---:|
| Best validation action loss | {best['validation_act']:.5f} at epoch {best['epoch']} |
| Final validation action loss | {rows[-1]['validation_act']:.5f} |
| Final validation state-latent std | {rows[-1]['validation_zstd']:.5f} |
| Best checkpoint size | {checkpoints['lewam_best.pt']['bytes']:,} bytes |
| Final completed epoch | 120 |

The upstream best-checkpoint rule is minimum validation action loss. This P
protocol splits sample starts and fits action statistics over the released
dataset; it is not an episode-held-out or training-only-statistics Q experiment.
Latent MSE and SIGReg are internal objectives, not comparable physical dynamics
metrics. One training fit and one evaluation seed do not establish replication
across training seeds, generalization, or a rich-supervision improvement.

## Native control evaluation

{outcome_text}

{f"The successful evaluation command took **{eval_command['elapsed_seconds']/60:.2f} minutes** including its initialization and video output." if evaluation else ""}

## Inspectable evidence

- [Complete training log]({relative(train / 'tc_training.log')}) and
  [command receipt]({relative(train / 'tc_training_command.json')}).
- [All epoch metrics as CSV]({relative(csv_path)}) and
  [training results JSON]({relative(args.training_run / 'training_results.json')}).
- [Checkpoint hashes]({relative(train / 'checkpoint_manifest.json')}); best SHA-256:
  `{checkpoints['lewam_best.pt']['sha256']}`.
- [Original worker failure]({relative(args.training_run / 'container_failure.log')}).

Checkpoints remain on `lewam-rich-supervision-storage` under
`/checkpoints/p_tc_seed42-20261019-v1/`; results/videos are under
`/eval/lewam_policy/p_tc_seed42-20261019-v1/`. Dataset/installed simulator version
and legacy dependency findings remain documented in [BOOTSTRAP_REPORT.md](BOOTSTRAP_REPORT.md).

The next research work is Q split/index/crop/annotation plumbing and the grounding
pilot after evaluating baseline quality. No Q arms, teacher cache jobs, or final
four-arm study have been launched.
'''
    if evaluation:
        report += f"\n[Recovered evaluation outcome]({relative(args.evaluation_run / 'baseline_eval/outcome.json')}) · [Complete evaluation log]({relative(args.evaluation_run / 'baseline_eval/tc_evaluation.log')}).\n"
    (output / "BASELINE_REPORT.md").write_text(report)
    atomic_json(args.training_run / "results_report_build.json", {"created_at": utc_now(),
        "matplotlib": matplotlib.__version__, "renderer_sha256": file_sha256(Path(__file__)),
        "training_log_sha256": file_sha256(train / "tc_training.log"),
        "report_sha256": file_sha256(output / "BASELINE_REPORT.md"),
        "figure_sha256": {p.name: file_sha256(p) for p in sorted(figures.glob("baseline_p_*"))}})
    print(json.dumps({"report": str(output / "BASELINE_REPORT.md"), "epochs": len(rows),
                      "best_validation_action_loss": best["validation_act"], "evaluation": evaluation}, indent=2))


if __name__ == "__main__":
    main()
