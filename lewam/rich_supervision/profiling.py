"""Bounded instrumentation around the unchanged upstream TC trainer.

Timing synchronizes CUDA, so this is a diagnostic workload, not a paper fit.
Pure summaries are kept independent of Torch for offline verification.
"""

from __future__ import annotations

import math
import os
from pathlib import Path
import statistics
import time


def process_tree_memory(*, proc_root: Path = Path("/proc"), pid: int | None = None) -> dict:
    """Read process-tree PSS/RSS fields; assess their interpretation separately.

    Field availability is not a physical-RAM validity guarantee in a virtualized
    procfs. Vanished children and missing fields remain explicit.
    """
    pid = os.getpid() if pid is None else pid
    parents = {}
    for directory in proc_root.iterdir():
        if not directory.name.isdigit():
            continue
        try:
            fields = dict(line.split(":", 1) for line in (directory / "status").read_text().splitlines() if ":" in line)
            parents[int(directory.name)] = int(fields["PPid"].strip())
        except (OSError, ValueError, KeyError):
            continue
    descendants = {pid}
    while True:
        expanded = descendants | {child for child, parent in parents.items() if parent in descendants}
        if expanded == descendants:
            break
        descendants = expanded
    rss, pss, accounted = 0, 0, 0
    for child in descendants:
        try:
            directory = proc_root / str(child)
            path = directory / "smaps_rollup"
            if not path.exists():
                path = directory / "smaps"
            lines = path.read_text().splitlines()
            pss_values = [int(line.split()[1]) for line in lines if line.startswith("Pss:")]
            rss_values = [int(line.split()[1]) for line in lines if line.startswith("Rss:")]
            if not pss_values or not rss_values:
                continue
            pss += sum(pss_values) * 1024
            rss += sum(rss_values) * 1024
            accounted += 1
        except (OSError, ValueError, KeyError):
            continue
    result = {"processes_found": len(descendants), "processes_accounted": accounted,
              "process_tree_memory_status": "available" if accounted == len(descendants) else "partial" if accounted else "unavailable"}
    if accounted:
        result.update(process_tree_pss_bytes=pss, process_tree_rss_bytes=rss)
    return result


def quantile(values: list[float], q: float) -> float:
    if not values or not 0 <= q <= 1 or any(not math.isfinite(v) or v < 0 for v in values):
        raise ValueError("Quantiles require finite nonnegative observations and q in [0, 1]")
    ordered = sorted(values)
    position = (len(ordered) - 1) * q
    lo, hi = math.floor(position), math.ceil(position)
    return ordered[lo] + (ordered[hi] - ordered[lo]) * (position - lo)


def assess_host_memory(samples: list[dict], allocation_bytes: int) -> dict:
    values = [s["process_tree_pss_bytes"] for s in samples
              if s.get("process_tree_memory_status") == "available"]
    if not values:
        return {"status": "unavailable", "usable_as_container_peak": False}
    maximum = max(values)
    # Field availability alone does not make virtualized procfs physical-RAM
    # accounting trustworthy. Keep the raw observation and reject the proxy.
    return {"status": "inconsistent_with_container_allocation" if maximum > allocation_bytes else "sampled_workload_only",
            "usable_as_container_peak": False, "raw_max_process_tree_pss_bytes": maximum,
            "configured_container_bytes": allocation_bytes,
            "scope": "Process-tree counters are not cgroup physical RAM; an out-of-envelope sum must not be presented as actual container usage"}


def distribution(values: list[float]) -> dict:
    return {"count": len(values), "mean": statistics.mean(values),
            "p10": quantile(values, .1), "median": quantile(values, .5),
            "p90": quantile(values, .9), "max": max(values)}


def summarize_batches(records: list[dict], *, warmup_per_epoch: int = 16) -> dict:
    if warmup_per_epoch < 0:
        raise ValueError("Warmup must be nonnegative")
    result = {}
    for mode in ("train", "validation"):
        selected = [r for r in records if r["mode"] == mode and r["batch_index"] >= warmup_per_epoch]
        if not selected or (mode == "train" and len(selected) < 100):
            raise ValueError("Need at least 100 steady training updates and a validation block")
        if not all(r["finite_loss"] for r in records if r["mode"] == mode):
            raise ValueError("Nonfinite loss observed")
        result[mode] = {"warmup_batches_excluded_per_epoch": warmup_per_epoch,
                       "observed_total_batches": sum(r["mode"] == mode for r in records)}
        for key in ("compute_seconds", "data_wait_seconds", "total_seconds"):
            result[mode][key] = distribution([r[key] for r in selected])
    return result


def resource_forecast(summary: dict, *, train_samples: int, validation_samples: int,
                      batch_size: int, checkpoint_seconds_per_epoch: float,
                      startup_seconds: float, evaluation_seconds_per_episode: float,
                      hourly_rate: float, epochs: int = 120, evaluation_episodes: int = 50) -> dict:
    if min(train_samples, validation_samples, batch_size, epochs, evaluation_episodes) <= 0:
        raise ValueError("Counts must be positive")
    for value in (checkpoint_seconds_per_epoch, startup_seconds, evaluation_seconds_per_episode, hourly_rate):
        if not math.isfinite(value) or value < 0:
            raise ValueError("Overheads and rates must be finite and nonnegative")
    train_batches = math.ceil(max(batch_size, train_samples) / batch_size)
    val_batches = math.ceil(max(batch_size, validation_samples) / batch_size)
    scenarios = []
    for name, statistic, contingency in (("low", "p10", 1.), ("central", "mean", 1.15), ("high", "p90", 1.3)):
        training = epochs * train_batches * summary["train"]["total_seconds"][statistic]
        validation = epochs * val_batches * summary["validation"]["total_seconds"][statistic]
        checkpoints = epochs * checkpoint_seconds_per_epoch
        evaluation = evaluation_episodes * evaluation_seconds_per_episode
        total = (training + validation + checkpoints + startup_seconds + evaluation) * contingency
        scenarios.append({"scenario": name, "batch_statistic": statistic,
            "contingency_multiplier": contingency, "training_seconds": training,
            "validation_seconds": validation, "checkpoint_seconds": checkpoints,
            "startup_seconds": startup_seconds, "evaluation_seconds": evaluation,
            "total_hours_with_contingency": total / 3600,
            "requested_resource_cost_usd": total / 3600 * hourly_rate})
    return {"epochs": epochs, "batch_size": batch_size, "train_samples": train_samples,
        "validation_samples": validation_samples, "train_batches_per_epoch": train_batches,
        "validation_batches_per_epoch": val_batches, "total_training_updates": epochs * train_batches,
        "evaluation_episodes": evaluation_episodes, "requested_resources_per_hour_usd": hourly_rate,
        "interval_meaning": "Planning scenarios from empirical batch spread plus explicit contingency; not confidence intervals",
        "exclusions": ["image build", "persistent storage", "egress", "provider/account pricing differences"],
        "limitations": ["Short-run cache and contention may differ from a multi-hour fit",
                        "Evaluation extrapolates only two engineering-smoke episodes; trained policy length may differ"],
        "scenarios": scenarios}


class TrainerProfiler:
    """Install and restore wrappers; preserve trainer RNG, samples, and math."""

    def __init__(self, trainer, torch):
        self.trainer, self.torch = trainer, torch
        self.records, self.blocks, self.saves = [], [], []
        self.loaders, self.pending, self.ready = [], None, None

    def __enter__(self):
        torch, trainer, owner = self.torch, self.trainer, self
        self.originals = trainer.make_loader, trainer.run_batch, torch.optim.AdamW.step, torch.save
        make_loader, run_batch, step, save = self.originals

        class TimedLoader:
            def __init__(self, inner, mode):
                self.inner, self.mode, self.epoch = inner, mode, 0

            def __iter__(self):
                self.epoch += 1
                block_start = time.perf_counter()
                iterator = iter(self.inner)
                index = 0
                while True:
                    started = time.perf_counter()
                    try:
                        batch = next(iterator)
                    except StopIteration:
                        break
                    owner.ready = {"mode": self.mode, "epoch": self.epoch, "batch_index": index,
                                   "data_wait_seconds": time.perf_counter() - started}
                    yield batch
                    index += 1
                owner.blocks.append({"mode": self.mode, "epoch": self.epoch,
                                     "batches": index, "elapsed_seconds": time.perf_counter() - block_start})

        def measured_loader(*args, **kwargs):
            inner = make_loader(*args, **kwargs)
            mode = "train" if not self.loaders else "validation"
            self.loaders.append({"mode": mode, "samples": len(inner.dataset), "batches": len(inner)})
            return TimedLoader(inner, mode)

        def measured_batch(*args, **kwargs):
            torch.cuda.synchronize()
            started = time.perf_counter()
            result = run_batch(*args, **kwargs)
            record = {**self.ready, "finite_loss": bool(torch.isfinite(result[0]).item()),
                      "batch_size": result[2]}
            if kwargs["train"]:
                self.pending = started, record
            else:
                torch.cuda.synchronize()
                record["compute_seconds"] = time.perf_counter() - started
                record["total_seconds"] = record["compute_seconds"] + record["data_wait_seconds"]
                self.records.append(record)
            return result

        def measured_step(optimizer, *args, **kwargs):
            result = step(optimizer, *args, **kwargs)
            torch.cuda.synchronize()
            started, record = self.pending
            record["compute_seconds"] = time.perf_counter() - started
            record["total_seconds"] = record["compute_seconds"] + record["data_wait_seconds"]
            self.records.append(record)
            self.pending = None
            return result

        def measured_save(obj, file, *args, **kwargs):
            started = time.perf_counter()
            result = save(obj, file, *args, **kwargs)
            path = Path(file)
            self.saves.append({"name": path.name, "bytes": path.stat().st_size,
                               "elapsed_seconds": time.perf_counter() - started})
            return result

        trainer.make_loader, trainer.run_batch = measured_loader, measured_batch
        torch.optim.AdamW.step, torch.save = measured_step, measured_save
        return self

    def __exit__(self, *exc):
        self.trainer.make_loader, self.trainer.run_batch, self.torch.optim.AdamW.step, self.torch.save = self.originals
