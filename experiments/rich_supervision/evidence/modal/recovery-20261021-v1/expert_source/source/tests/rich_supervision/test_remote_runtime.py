"""Offline tests of remote acquisition integrity and bounded command contracts."""

import hashlib
import io
import json
from pathlib import Path
import tarfile
from types import SimpleNamespace

import pytest

from lewam.rich_supervision.remote_runtime import (
    acquire_toolhang, evaluation_smoke_command, evidence_bundle, extract_evidence,
    run_logged, training_smoke_command, validate_run_id,
)


@pytest.fixture
def hub(tmp_path):
    payload = b"synthetic acquisition fixture, not an HDF5 benchmark"
    digest = hashlib.sha256(payload).hexdigest()
    sibling = SimpleNamespace(rfilename="toolhang.h5", size=len(payload), lfs=SimpleNamespace(sha256=digest))
    info = SimpleNamespace(sha="a" * 40, siblings=[sibling], card_data={"license": "test-license"})

    class API:
        def dataset_info(self, repo, files_metadata):
            assert repo == "LeWAM/lewam-toolhang" and files_metadata is True
            return info

    def download(**kwargs):
        assert kwargs["revision"] == "a" * 40
        assert kwargs["repo_type"] == "dataset" and kwargs["token"] is False
        path = Path(kwargs["local_dir"]) / kwargs["filename"]
        path.write_bytes(payload)
        return str(path)

    return API(), download, info


def test_hub_acquisition_pins_revision_and_lfs_hash(tmp_path, hub):
    api, download, info = hub
    receipt = acquire_toolhang(tmp_path, api=api, downloader=download)
    assert receipt["sha256"] == info.siblings[0].lfs.sha256
    assert receipt["revision"] == "a" * 40
    assert receipt["license"] == "test-license"
    assert json.loads((tmp_path / "datasets/toolhang_source_manifest.json").read_text()) == receipt


def test_hub_checksum_mismatch_does_not_publish_source_manifest(tmp_path, hub):
    api, download, info = hub
    info.siblings[0].lfs.sha256 = "0" * 64
    with pytest.raises(ValueError, match="differs"):
        acquire_toolhang(tmp_path, api=api, downloader=download)
    assert not (tmp_path / "datasets/toolhang_source_manifest.json").exists()


def test_hub_missing_checksum_or_unpinned_revision_fails_before_download(tmp_path, hub):
    api, download, info = hub
    info.sha = "main"
    with pytest.raises(ValueError, match="immutable"):
        acquire_toolhang(tmp_path, api=api, downloader=download)
    info.sha = "a" * 40
    info.siblings[0].lfs.sha256 = None
    with pytest.raises(ValueError, match="LFS SHA"):
        acquire_toolhang(tmp_path, api=api, downloader=download)


@pytest.mark.parametrize("run_id", ["../escape", "", "bad/path", "a b", "x" * 81])
def test_remote_run_id_cannot_escape_persistent_storage(run_id):
    with pytest.raises(ValueError):
        validate_run_id(run_id)


def test_smoke_uses_tc_not_goal_reaching_and_keeps_native_model_settings(tmp_path):
    training = training_smoke_command(tmp_path, "safe-run")
    assert training[training.index("--config-name") + 1] == "tc"
    assert "train.epochs=2" in training and "train.steps_per_epoch=8" in training
    assert "train.batch_size=64" in training and "train.precision=fp32" in training
    assert not any(item.startswith("model.") for item in training)
    evaluation = evaluation_smoke_command("safe-run")
    assert "eval.full_traj=true" in evaluation and "eval.task_only=true" in evaluation
    assert "eval.mode=lewam_policy" in evaluation and "eval.num_eval=2" in evaluation


def test_bundles_keep_large_data_and_models_remote(tmp_path):
    source, target = tmp_path / "source", tmp_path / "target"
    source.mkdir()
    (source / "summary.json").write_text('{"status":"fixture"}')
    (source / "data.h5").write_bytes(b"not for download")
    (source / "model.pt").write_bytes(b"not for download")
    extract_evidence(evidence_bundle(source), target)
    assert (target / "summary.json").exists()
    assert not (target / "data.h5").exists() and not (target / "model.pt").exists()


def test_remote_evidence_cannot_traverse_paths(tmp_path):
    payload = io.BytesIO()
    with tarfile.open(fileobj=payload, mode="w:gz") as archive:
        member = tarfile.TarInfo("../escape.txt")
        member.size = 3
        archive.addfile(member, io.BytesIO(b"bad"))
    with pytest.raises(ValueError, match="Unsafe"):
        extract_evidence(payload.getvalue(), tmp_path / "results")
    assert not (tmp_path / "escape.txt").exists()


def test_failed_remote_command_preserves_logs_and_exit_status(tmp_path):
    import sys
    result = run_logged([sys.executable, "-c", "print('fixture failure'); raise SystemExit(7)"],
                        root=tmp_path, output=tmp_path / "results", name="fixture", timeout=5)
    assert result["status"] == "failed" and result["returncode"] == 7
    assert "fixture failure" in result["output_tail"]
    assert json.loads((tmp_path / "results/fixture_command.json").read_text())["returncode"] == 7
