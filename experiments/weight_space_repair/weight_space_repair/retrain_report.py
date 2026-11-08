"""Independent read-only coverage/weight audit and training-curve export."""
import argparse
import json
from pathlib import Path
from collections import Counter

import numpy as np
import torch

from lewam.rich_supervision.provenance import atomic_json
from .checkpoints import load_state_dict, sha256_file


def verify_ledger(ledger, rows, passes):
    if [r["update"] for r in ledger] != list(range(1, len(ledger)+1)):
        raise ValueError("optimizer ledger is not contiguous")
    for epoch in range(1, passes+1):
        selected = [r for r in ledger if r["pass_number"] == epoch]
        for source, n in rows.items():
            count = Counter(i for r in selected for i in r[source+"_indices"])
            if set(count) != set(range(n)) or any(v != 1 for v in count.values()):
                raise ValueError(f"non-exact row coverage: pass{epoch} {source}")
    if any(not 1 <= r["pass_number"] <= passes for r in ledger):
        raise ValueError("unexpected pass in optimizer ledger")


def report(run, output):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    run, output = map(Path, (run, output))
    done = json.loads((run / "completion.json").read_text())
    if done["status"] != "complete" or done["historical_checkpoint_reproduced"]:
        raise ValueError("expected completed new rich checkpoint")
    contract = json.loads((run / "intent.json").read_text())["contract"]
    if sha256_file(run / "lewam_pass5.pt") != done["checkpoint_sha256"]:
        raise ValueError("trained checkpoint hash mismatch")
    for path in contract["source_files"]:
        snapshot = run / "source" / Path(path).relative_to(Path(contract["repository"]))
        if sha256_file(snapshot) != contract["hashes"][path]:
            raise ValueError("archived training implementation mismatch")
    saved = torch.load(run / "latest.pt", map_location="cpu", weights_only=False)
    if saved["cursor"] != done["updates"] or saved["contract_sha256"] != done["contract_sha256"]:
        raise ValueError("optimizer/native checkpoint identity mismatch")
    verify_ledger(saved["ledger"], contract["rows"], contract["passes"])
    for source, count in saved["counts"].items():
        if len(count) != contract["rows"][source] or not np.all(count == contract["passes"]):
            raise ValueError("coverage counter mismatch")
    source = load_state_dict(contract["checkpoint"])
    trained = load_state_dict(run / "lewam_pass5.pt")
    groups = {}
    for name, tensor in trained.items():
        if not torch.equal(tensor, saved["model"][name]):
            raise ValueError("deployable checkpoint differs from optimizer checkpoint")
        if not torch.isfinite(tensor).all():
            raise ValueError("nonfinite trained tensor")
        if name.endswith(("running_mean", "running_var", "num_batches_tracked")):
            if not torch.equal(tensor, source[name]):
                raise ValueError("BN running buffer changed")
            continue
        group = "encoder" if name.startswith("encoder.") else "transformer" if name.startswith("blocks.") else "heads_and_embeddings"
        delta = tensor.double()-source[name].double()
        row = groups.setdefault(group, dict(elements=0, changed=0, delta_squared=0.))
        row["elements"] += tensor.numel(); row["changed"] += int((tensor != source[name]).sum())
        row["delta_squared"] += float(delta.square().sum())
    for row in groups.values():
        row["delta_l2"] = row.pop("delta_squared")**.5
    output.mkdir(parents=True, exist_ok=False)
    history = saved["history"]
    figure, axes = plt.subplots(1, 3, figsize=(13, 3.7))
    for ax, key, title in zip(axes, ("ordinary_loss", "corrective_loss", "preservation_loss"),
            ("Ordinary native objective", "Corrective native objective", "Action-flow preservation")):
        values = [r[key] for r in history]
        ax.plot(range(1, 6), values, marker="o", color="#2878b5")
        ax.set_xticks(range(1, 6)); ax.set_xlabel("Complete data pass")
        ax.set_title(title, fontsize=11); ax.set_ylabel("Mean minibatch objective")
        ax.spines[["top", "right"]].set_visible(False)
    figure.suptitle("New FIT-rich LeWAM · fixed five-pass continuation", fontweight="bold")
    figure.text(.02, .01, "Training curves only: no manipulation-success or repair claim.", fontsize=9)
    figure.tight_layout(rect=[0, .05, 1, .93])
    figure.savefig(output / "training.png", dpi=160); figure.savefig(output / "training.svg")
    plt.close(figure)
    result = dict(status="verified", checkpoint_sha256=done["checkpoint_sha256"], updates=done["updates"],
        passes=5, counts=done["counts"], weight_changes=groups, native_checkpoint_matches_optimizer=True,
        bn_buffers_exact=True, exact_per_row_coverage_verified=True,
        run_completion_sha256=sha256_file(run / "completion.json"),
        training_curve_sha256=sha256_file(output / "training.png"))
    atomic_json(output / "verification.json", result)
    return result


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run",type=Path,required=True);parser.add_argument("--output",type=Path,required=True)
    a=parser.parse_args();print(json.dumps(report(a.run,a.output),indent=2))
