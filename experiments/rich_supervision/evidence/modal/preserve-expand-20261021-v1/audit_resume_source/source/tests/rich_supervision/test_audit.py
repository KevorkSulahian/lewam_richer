"""Gate decisions stay explicit when runtime, metadata, or source is incomplete."""

import json
from pathlib import Path

import pytest

from lewam.rich_supervision import audit
from lewam.rich_supervision.provenance import atomic_json


ROOT = Path(__file__).resolve().parents[2]


@pytest.fixture
def passing_runtime():
    versions = {"torch": "2.7.1", "torchvision": "0.22.1", "numpy": "1.26.4",
        "h5py": "3.16.0", "hdf5plugin": "6.0.0", "hydra": "1.3.2",
        "stable_worldmodel": "0.1.1", "stable_pretraining": "0.1.7", "mujoco": "3.8.1",
        "dm_control": "1.0.41", "robosuite": "1.5.1", "robomimic": "0.5.0"}
    return {"result": {"packages": {name: {"available": True, "version": version} for name, version in versions.items()},
        "torch": {"cuda_allocation_passed": True},
        "upstream_imports": {"lewam.train.datasets": {"passed": True}, "lewam.models.lewam": {"passed": True}}}}


def test_unrun_integration_cannot_pass_gate(monkeypatch, passing_runtime):
    monkeypatch.setattr(audit, "probe_runtime", lambda *args: passing_runtime)
    monkeypatch.setattr(audit, "run_command", lambda *args, **kwargs: {"returncode": 0})
    result = audit.collect_audit(ROOT, ROOT / "experiments/rich_supervision/protocol.json")
    assert result["gate_G0_passed"] is False
    assert result["checks"]["runtime_dependencies"]["passed"] is True
    assert result["checks"]["benchmark_data"]["passed"] is False
    assert result["checks"]["toolhang_simulator"]["passed"] is False
    assert result["checks"]["hub_revisions_and_licenses"]["passed"] is False


@pytest.mark.parametrize("synthetic,pinned", [(True, True), (False, False)])
def test_synthetic_or_unpinned_data_cannot_unlock_runtime(monkeypatch, passing_runtime, tmp_path, synthetic, pinned):
    monkeypatch.setattr(audit, "probe_runtime", lambda *args: passing_runtime)
    monkeypatch.setattr(audit, "run_command", lambda *args, **kwargs: {"returncode": 0})
    monkeypatch.setattr(audit, "probe_hub_metadata", lambda: {name: {"status": "passed", "revision": "c" * 40,
        "license": "mit"} for name in ["dataset", "gr_checkpoint", "teacher"]})
    monkeypatch.setattr(audit, "inspect_hdf5", lambda *args, **kwargs: {"status": "passed",
        "dataset_sha256": "f" * 64, "provenance_complete": True, "synthetic": synthetic})
    config = json.loads((ROOT / "experiments/rich_supervision/protocol.json").read_text())
    config["dataset"].update(sha256="f" * 64 if pinned else None, revision="c" * 40 if pinned else None)
    config_path = tmp_path / "config.json"
    atomic_json(config_path, config)
    result = audit.collect_audit(ROOT, config_path, dataset=tmp_path / "fixture.h5", probe_network=True, probe_simulator=True)
    assert result["gate_G0_passed"] is False
    assert result["checks"]["benchmark_data"]["passed"] is False


def test_wrong_dependency_version_blocks_gate(monkeypatch, passing_runtime):
    passing_runtime["result"]["packages"]["mujoco"]["version"] = "3.10.0"
    monkeypatch.setattr(audit, "probe_runtime", lambda *args: passing_runtime)
    monkeypatch.setattr(audit, "run_command", lambda *args, **kwargs: {"returncode": 0})
    result = audit.collect_audit(ROOT, ROOT / "experiments/rich_supervision/protocol.json")
    assert result["checks"]["runtime_dependencies"]["passed"] is False
    assert "expected 3.8.1" in str(result["blockers"])
