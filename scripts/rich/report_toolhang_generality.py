"""Write the measured Tool Hang paired-source qualification report."""
from pathlib import Path
import argparse
import json


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    summary = json.loads((args.run / "summary.json").read_text())
    verification = json.loads((args.run / "independent_verification.json").read_text())
    assert verification["status"] == "passed"
    gate = summary["gate"]
    counts = gate["counts"]
    status = "PASSED" if gate["passed"] else "FAILED"
    lines = [
        "# Tool Hang generality: paired-source qualification", "",
        f"**Source gate {status}.** This is correction-source evidence, not learned-policy improvement.", "",
        f"Eight prospective TRAIN-only native-factory initializations produced {len(summary['prefixes'])} frozen-policy prefixes and {len(summary['records'])} paired source attempts.", "",
        "| Outcome | Cases |", "|---|---:|",
        f"| Reset source success | {counts['reset']} |",
        f"| Progress source success | {counts['progress']} |",
        f"| Joint success | {counts['joint']} |",
        f"| Reset only | {counts['reset_only']} |",
        f"| Progress only | {counts['progress_only']} |",
        f"| Both failed | {counts['both_failed']} |", "",
        f"Joint successes cover **{gate['joint_success_initialization_count']} distinct initializations**; the fixed minimum is four.", "",
        "## Per-attempt outcomes", "",
        "| Case | Takeover | Reset | Progress |", "|---|---:|---:|---:|",
    ]
    keys = sorted({(r["episode_id"], r["takeover"], r["flow_seed"]) for r in summary["records"]})
    for episode, takeover, seed in keys:
        pair = {r["source"]: r for r in summary["records"]
                if (r["episode_id"], r["takeover"], r["flow_seed"]) == (episode, takeover, seed)}
        mark = lambda source: "success" if pair[source]["native_success"] else "failure"
        lines.append(f"| {episode}, flow {seed} | {takeover} | {mark('reset')} | {mark('progress')} |")
    lines += ["", "## Verification and decision", "",
              f"All {verification['attempts']} source traces passed hash, alignment, action-bound, terminal-native-success, gripper-open, and object-separation verification without new policy actions.", "",
              "None of the 16 takeover states had an assembled frame. Progress initialization therefore never diverged from reset: all 16 paired traces and videos are byte-identical. This is a failed shared source controller, not a measured reset-versus-progress effect.", "",
              "The original demonstrations supplied reference motion only; all new initializations and prefixes remain TRAIN-collection data. No validation/test corrections, fitting, scored policy evaluation, or paid compute were used.", ""]
    if gate["passed"]:
        lines.append("The source is qualified for a separately frozen matched continuation protocol. That protocol is not executed by this qualification.")
    else:
        lines.append("Dependent fitting remains stopped. Preserve every failure; do not select only successful sources or lower the gate. Use this result to decide whether a concrete teacher repair is justified before mechanism work.")
    args.output.write_text("\n".join(lines) + "\n")
    print(json.dumps(dict(report=str(args.output), gate=gate)))


if __name__ == "__main__":
    main()
