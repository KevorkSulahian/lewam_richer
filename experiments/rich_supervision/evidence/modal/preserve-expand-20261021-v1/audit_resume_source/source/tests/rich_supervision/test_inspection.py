"""Synthetic fixtures exercise input-integrity failures before expensive runs."""

import hashlib
import json
from pathlib import Path
import subprocess
import sys

import h5py
import numpy as np
import pytest

from lewam.rich_supervision.inspection import inspect_hdf5


@pytest.fixture
def dataset(tmp_path):
    path = tmp_path / "fixture.h5"
    images = np.arange(8 * 6 * 6 * 3, dtype=np.uint16).reshape(8, 6, 6, 3).astype(np.uint8)
    with h5py.File(path, "w") as handle:
        handle.attrs["synthetic"] = True
        handle["pixels"] = images
        handle["pixels_wrist"] = images.transpose(0, 3, 1, 2)
        handle["action"] = np.linspace(-1, 1, 8 * 7, dtype=np.float32).reshape(8, 7)
        handle["ep_offset"] = [0, 4]
        handle["ep_len"] = [4, 4]
        handle["episode_idx"] = [10] * 4 + [25] * 4
        handle["step_idx"] = [0, 1, 2, 3] * 2
    return path


def inspect(path, **kwargs):
    return inspect_hdf5(path, image_size=6, synthetic=True, **kwargs)


def replace_column(path, name, values):
    with h5py.File(path, "a") as handle:
        del handle[name]
        handle[name] = values


def test_valid_multiview_hashes_are_canonical_rgb(dataset):
    result = inspect(dataset, views=("pixels", "pixels_wrist"))
    assert result["status"] == "passed", result["errors"]
    assert result["synthetic"] is True
    assert result["episode_count"] == 2
    assert result["episodes"][1]["episode_idx"] == 25
    assert result["decoded_sample_count"] == 8
    with h5py.File(dataset) as handle:
        expected = hashlib.sha256(handle["pixels"][0].tobytes()).hexdigest()
    assert result["frames"][0]["image_sha256"] == expected
    assert result["frames"][4]["image_sha256"] == expected
    assert result["dataset_sha256"] == hashlib.sha256(dataset.read_bytes()).hexdigest()
    assert result["provenance_complete"] is True


def test_repeated_episode_metadata_is_validated_and_canonicalized(dataset):
    replace_column(dataset, "ep_offset", [0] * 4 + [4] * 4)
    replace_column(dataset, "ep_len", [4] * 8)
    result = inspect(dataset)
    assert result["status"] == "passed", result["errors"]
    assert result["episode_count"] == 2


def test_file_fixture_marker_cannot_be_dropped_from_receipt(dataset):
    result = inspect_hdf5(dataset, image_size=6)
    assert result["status"] == "passed"
    assert result["synthetic"] is True


@pytest.mark.parametrize("column,values,error", [
    ("ep_offset", [0, 3], "gap, overlap"),
    ("ep_offset", [0, 5], "gap, overlap"),
    ("ep_offset", [0, -1], "nonnegative"),
    ("ep_offset", [0.0, 4.0], "integer"),
    ("ep_len", [4, 0], "positive"),
    ("ep_len", [4, 3], "cover every"),
    ("ep_len", [4, 6], "out-of-bounds"),
    ("ep_len", [4], "equal nonzero length"),
    ("step_idx", [0, 1, 2, 3, 0, 2, 3, 4], "step_idx"),
    ("episode_idx", [10] * 5 + [25] * 3, "changes within"),
    ("episode_idx", [10] * 8, "reuses an ID"),
])
def test_rejects_episode_corruption(dataset, column, values, error):
    replace_column(dataset, column, values)
    result = inspect(dataset)
    assert result["status"] == "failed"
    assert any(error in message for message in result["errors"])


def test_conflicting_repeated_lengths_are_not_silently_deduplicated(dataset):
    replace_column(dataset, "ep_offset", [0, 0, 4])
    replace_column(dataset, "ep_len", [4, 3, 4])
    result = inspect(dataset)
    assert result["status"] == "failed"
    assert "Conflicting" in result["errors"][0]


@pytest.mark.parametrize("value", [float("nan"), float("inf"), float("-inf")])
def test_nonfinite_actions_are_counted_and_fail_closed(dataset, value):
    with h5py.File(dataset, "a") as handle:
        handle["action"][3, 0] = value
    result = inspect(dataset)
    assert result["status"] == "failed"
    assert result["actions"]["nonfinite_rows"] == 1
    json.dumps(result, allow_nan=False)


def test_wrong_camera_shape_and_missing_columns_fail(dataset):
    result = inspect(dataset, views=("missing_camera",))
    assert result["status"] == "failed"
    assert "Missing HDF5 columns" in result["errors"][0]
    replace_column(dataset, "pixels", np.zeros((8, 5, 5, 3), dtype=np.uint8))
    result = inspect(dataset)
    assert result["status"] == "failed"
    assert "Invalid image" in result["errors"][0]


def test_external_dependencies_cannot_claim_complete_provenance(dataset, tmp_path):
    companion = tmp_path / "companion.h5"
    with h5py.File(companion, "w") as handle:
        handle["data"] = [1, 2]
    with h5py.File(dataset, "a") as handle:
        handle["external"] = h5py.ExternalLink(str(companion), "data")
    result = inspect(dataset)
    assert result["status"] == "failed"
    assert any("companion manifest" in message for message in result["errors"])


def test_hash_mismatch_and_skipped_hash_do_not_establish_input_identity(dataset):
    result = inspect(dataset, expected_sha256="0" * 64)
    assert result["status"] == "failed"
    assert "SHA-256" in result["errors"][0]
    diagnostic = inspect(dataset, hash_file=False)
    assert diagnostic["provenance_complete"] is False
    result = inspect(dataset, expected_sha256="0" * 64, hash_file=False)
    assert result["status"] == "failed"


def test_cli_writes_failure_receipt_and_exits_nonzero(dataset, tmp_path):
    output = tmp_path / "receipt.json"
    script = Path(__file__).resolve().parents[2] / "scripts/rich/inspect_data.py"
    process = subprocess.run([sys.executable, str(script), "--dataset", str(dataset),
        "--output", str(output), "--synthetic", "--image-size", "7"], capture_output=True, text=True)
    assert process.returncode == 1
    assert json.loads(output.read_text())["status"] == "failed"
    assert json.loads(output.read_text())["synthetic"] is True


def test_cli_does_not_overwrite_source_input(dataset):
    original = dataset.read_bytes()
    script = Path(__file__).resolve().parents[2] / "scripts/rich/inspect_data.py"
    process = subprocess.run([sys.executable, str(script), "--dataset", str(dataset),
        "--output", str(dataset)], capture_output=True, text=True)
    assert process.returncode != 0
    assert dataset.read_bytes() == original
