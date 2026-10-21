"""Small, dependency-free provenance helpers shared by audit commands."""

from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import tempfile


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def file_sha256(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(4 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def atomic_json(path: str | Path, value: object) -> None:
    """Commit complete, strict JSON in the destination filesystem."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n"
    temp = None
    try:
        with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent,
                                         prefix=f".{path.name}.", delete=False) as handle:
            temp = Path(handle.name)
            handle.write(payload)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temp, path)
    finally:
        if temp is not None:
            temp.unlink(missing_ok=True)


def verify_source_snapshot(repo_root: str | Path, manifest_path: str | Path) -> dict:
    """Check original source bytes against the pinned acquisition receipt.

    This verifies the imported subset, not upstream Git history or omitted assets.
    Extensions may add files without changing the original source file hashes.
    """
    root = Path(repo_root).resolve()
    manifest_path = Path(manifest_path)
    manifest = json.loads(manifest_path.read_text())
    errors, seen = [], set()
    records = manifest.get("files", [])
    if not records:
        errors.append("Snapshot contains no file records")
    for record in records:
        relative = PurePosixPath(record["path"])
        name = str(relative)
        if relative.is_absolute() or ".." in relative.parts or name in seen:
            errors.append(f"Unsafe or duplicate snapshot path: {name}")
            continue
        seen.add(name)
        path = root / relative
        if not path.resolve().is_relative_to(root) or path.is_symlink():
            errors.append(f"Source path escapes root or is a symlink: {name}")
            continue
        if not path.is_file():
            errors.append(f"Missing source file: {name}")
            continue
        content = path.read_bytes()
        blob_hash = hashlib.sha1(b"blob " + str(len(content)).encode() + b"\0" + content).hexdigest()
        if len(content) != record["size"] or blob_hash != record["git_blob_sha"] or hashlib.sha256(content).hexdigest() != record["sha256"]:
            errors.append(f"Source content changed: {name}")
        executable = bool(path.stat().st_mode & 0o111)
        if executable != (record["mode"] == "100755"):
            errors.append(f"Source executable mode changed: {name}")
    return {
        "status": "passed" if not errors else "failed",
        "upstream_revision": manifest.get("revision"),
        "upstream_tree_sha": manifest.get("tree_sha"),
        "acquisition": manifest.get("acquisition"),
        "scope": manifest.get("scope"),
        "excluded": manifest.get("excluded", []),
        "verified_file_count": len(records) if not errors else None,
        "manifest_sha256": file_sha256(manifest_path),
        "errors": errors,
    }
