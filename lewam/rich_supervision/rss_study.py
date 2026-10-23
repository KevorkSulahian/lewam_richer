"""Prospective RSS study contracts; no dependency on Torch or Modal."""
from __future__ import annotations

import copy
import math
from pathlib import Path

RUN_ID = "rss-progress-20261024-v1"
ALLOCATIONS = {"diagnostics": 30., "collection": 40., "development": 60.,
               "confirmation": 110., "extension": 40., "overhead": 20.}
# Modal public pricing, inspected 2026-10-24 (local date). No free credits assumed.
RATES = {"L40S": .000542, "cpu_core": .0000131, "memory_gib": .00000222,
         "volume_gib_month": .09, "egress_gib": .04}


def output_root(storage):
    return Path(storage) / "results/rich_supervision/modal" / RUN_ID


def resource_bound(seconds, *, gpu=False, cpu=8, memory=96, startup=600):
    """Conservative requested-resource estimate, not an invoice or account cap."""
    if not all(math.isfinite(x) and x >= 0 for x in (seconds, cpu, memory, startup)):
        raise ValueError("Nonnegative finite resource limits required")
    rate = cpu * RATES["cpu_core"] + memory * RATES["memory_gib"]
    if gpu:
        rate += RATES["L40S"]
    return (seconds + startup) * rate


def new_budget():
    return {"run_id": RUN_ID, "ceiling_usd": 300., "allocations": ALLOCATIONS.copy(),
            "rates": RATES.copy(), "entries": {}, "invoice_reconciled": False}


def reserve(budget, stage, category, maximum_usd):
    """Pure validation; caller must persist the reservation before submitting.

    Unknown/unreconciled spending keeps its full reservation. No automatic
    release of unused allocations; extension reserve is separately protected.
    """
    if budget.get("run_id") != RUN_ID or budget.get("ceiling_usd") != 300.:
        raise ValueError("Wrong study budget")
    if budget.get("allocations") != ALLOCATIONS:
        raise ValueError("Budget allocations changed")
    if stage in budget["entries"]:
        raise ValueError("Stage already reserved; inspect/reattach instead")
    if category not in ALLOCATIONS or not math.isfinite(maximum_usd) or maximum_usd <= 0:
        raise ValueError("Invalid reservation")
    entries = list(budget["entries"].values())
    if sum(e["maximum_usd"] for e in entries) + maximum_usd > 300. + 1e-9:
        raise ValueError("Study ceiling exceeded")
    if sum(e["maximum_usd"] for e in entries if e["category"] == category) + maximum_usd > ALLOCATIONS[category] + 1e-9:
        raise ValueError("Stage allocation exceeded")
    result = copy.deepcopy(budget)
    result["entries"][stage] = {"category": category, "maximum_usd": maximum_usd,
                                "state": "reserved", "actual_usd": None}
    return result


def diagnostic_gate(receipt):
    """Only engineering/optimization checks gate collection; probes are descriptive."""
    checks = receipt.get("checks", {})
    required = ("source_identity", "train_only", "sample_alignment", "routing",
                "native_parity", "finite_gradients", "parameter_updates", "tiny_memorization")
    missing = [key for key in required if checks.get(key) is not True]
    return {"passed": not missing, "failed_or_missing": missing,
            "observability_probes_are_causal": False, "policy_improvement_established": False}


def paired_source_gate(records):
    """Keep all attempts; only paired successful continuations enter paired fits."""
    ids = [r["takeover_id"] for r in records]
    if len(ids) != len(set(ids)):
        raise ValueError("Duplicate takeover identity")
    if any(r.get("partition") != "train" for r in records):
        raise ValueError("Non-TRAIN correction source")
    selected = [r for r in records if r["reset_success"] and r["progress_success"]
                and r["restoration_verified"]]
    demos = len({r["episode_id"] for r in selected})
    return {"passed": len(selected) >= 30 and demos >= 20,
            "paired_successes": len(selected), "distinct_train_starts": demos,
            "selected": [r["takeover_id"] for r in selected], "attempts": len(records)}


def choose_duration(scores):
    """One common duration, mean of four factorial arms on development only."""
    if set(scores) != {2, 5, 10}:
        raise ValueError("Need all declared durations")
    for row in scores.values():
        if set(row) != {"A", "B", "C", "D"} or any(not math.isfinite(v) or not 0 <= v <= 1 for v in row.values()):
            raise ValueError("Incomplete development factorial")
    return max(sorted(scores), key=lambda p: sum(scores[p].values()) / 4)
