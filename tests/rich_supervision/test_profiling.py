"""Verify steady-state selection and full-run arithmetic before buying GPU time."""

import json
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

import pytest

from lewam.rich_supervision.profiling import TrainerProfiler, resource_forecast, summarize_batches


def records():
    return [{"mode": mode, "epoch": epoch, "batch_index": index, "finite_loss": True,
             "compute_seconds": 99. if index < 16 else .2 if mode == "train" else .1,
             "data_wait_seconds": .01, "total_seconds": 99.01 if index < 16 else .21 if mode == "train" else .11}
            for mode in ("train", "validation") for epoch in (1, 2) for index in range(128)]


def test_warmup_is_removed_from_each_phase_and_each_epoch():
    result = summarize_batches(records())
    assert result["train"]["total_seconds"]["count"] == 224
    assert result["train"]["total_seconds"]["median"] == .21
    assert result["validation"]["total_seconds"]["mean"] == .11


@pytest.mark.parametrize("failure", ["short", "nan_loss", "nan_time"])
def test_bad_or_insufficient_profile_cannot_support_budget(failure):
    data = records()
    if failure == "short":
        data = [r for r in data if r["batch_index"] < 20]
    elif failure == "nan_loss":
        data[0]["finite_loss"] = False
    else:
        data[40]["total_seconds"] = float("nan")
    with pytest.raises(ValueError):
        summarize_batches(data)


def test_forecast_counts_partial_batches_and_explicit_contingencies():
    result = resource_forecast(summarize_batches(records()), train_samples=85466, validation_samples=9496,
        batch_size=64, checkpoint_seconds_per_epoch=1, startup_seconds=10,
        evaluation_seconds_per_episode=30, hourly_rate=1.25)
    assert result["train_batches_per_epoch"] == 1336
    assert result["validation_batches_per_epoch"] == 149
    assert result["total_training_updates"] == 160320
    central = result["scenarios"][1]
    expected = (120 * (1336 * .21 + 149 * .11 + 1) + 10 + 50 * 30) * 1.15 / 3600
    assert central["total_hours_with_contingency"] == pytest.approx(expected)
    assert central["requested_resource_cost_usd"] == pytest.approx(expected * 1.25)


def test_wrappers_are_restored_on_failure():
    originals = [lambda: None for _ in range(4)]
    trainer = SimpleNamespace(make_loader=originals[0], run_batch=originals[1])
    torch = SimpleNamespace(optim=SimpleNamespace(AdamW=SimpleNamespace(step=originals[2])), save=originals[3])
    with pytest.raises(RuntimeError):
        with TrainerProfiler(trainer, torch):
            raise RuntimeError("fixture abort")
    assert [trainer.make_loader, trainer.run_batch, torch.optim.AdamW.step, torch.save] == originals


def test_dry_run_needs_no_torch_gpu_or_dataset(tmp_path):
    root = Path(__file__).resolve().parents[2]
    output = tmp_path / "no-output"
    result = subprocess.run([sys.executable, "scripts/rich/profile_baseline.py", "--storage", str(tmp_path),
        "--output", str(output), "--run-id", "fixture-profile", "--dry-run"],
        cwd=root, text=True, capture_output=True, check=True)
    payload = json.loads(result.stdout)
    assert payload["training_updates"] == 256 and payload["steady_updates_after_warmup"] == 224
    assert not output.exists()
