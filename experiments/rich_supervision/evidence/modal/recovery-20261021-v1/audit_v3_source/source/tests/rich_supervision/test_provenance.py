import hashlib
import json

import pytest

from lewam.rich_supervision.provenance import atomic_json, verify_source_snapshot


def manifest_for(root):
    source = root / "source.py"
    source.write_bytes(b"original\n")
    payload = source.read_bytes()
    manifest = root / "manifest.json"
    atomic_json(manifest, {"revision": "a" * 40, "files": [{"path": "source.py", "size": len(payload),
        "sha256": hashlib.sha256(payload).hexdigest(),
        "git_blob_sha": hashlib.sha1(b"blob " + str(len(payload)).encode() + b"\0" + payload).hexdigest(),
        "mode": "100644"}]})
    return source, manifest


def test_snapshot_detects_source_drift(tmp_path):
    source, manifest = manifest_for(tmp_path)
    assert verify_source_snapshot(tmp_path, manifest)["status"] == "passed"
    source.write_bytes(b"modified\n")
    result = verify_source_snapshot(tmp_path, manifest)
    assert result["status"] == "failed"
    assert result["verified_file_count"] is None


def test_snapshot_rejects_path_traversal_and_duplicate_records(tmp_path):
    _, manifest = manifest_for(tmp_path)
    data = json.loads(manifest.read_text())
    data["files"].append(data["files"][0].copy())
    atomic_json(manifest, data)
    assert verify_source_snapshot(tmp_path, manifest)["status"] == "failed"
    data["files"][0]["path"] = "../source.py"
    atomic_json(manifest, data)
    assert verify_source_snapshot(tmp_path, manifest)["status"] == "failed"


def test_strict_json_cannot_overwrite_receipt_with_nonfinite_value(tmp_path):
    path = tmp_path / "receipt.json"
    atomic_json(path, {"status": "original"})
    with pytest.raises(ValueError):
        atomic_json(path, {"metric": float("nan")})
    assert json.loads(path.read_text()) == {"status": "original"}


def test_snapshot_rejects_symlinked_source(tmp_path):
    source, manifest = manifest_for(tmp_path)
    target = tmp_path / "other.py"
    source.rename(target)
    source.symlink_to(target)
    assert verify_source_snapshot(tmp_path, manifest)["status"] == "failed"
