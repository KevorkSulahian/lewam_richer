"""Read-only HDF5 inspection before any training or annotation joins.

No Torch or simulator imports are needed. The optional hdf5plugin import registers
compressed image filters when installed; decompression failures stay explicit.
"""

from __future__ import annotations

import hashlib
import importlib
from pathlib import Path

from .provenance import file_sha256, utc_now


def _episode_vector(values, name, np):
    array = np.asarray(values)
    if array.ndim == 2 and array.shape[1] == 1:
        array = array[:, 0]
    if array.ndim != 1 or not np.issubdtype(array.dtype, np.integer):
        raise ValueError(f"{name} must be a one-dimensional integer column")
    return array.astype(np.int64, copy=False)


def inspect_hdf5(
    path: str | Path,
    *,
    views: tuple[str, ...] = ("pixels",),
    image_size: int = 224,
    action_dim: int | None = 7,
    synthetic: bool = False,
    expected_sha256: str | None = None,
    hash_file: bool = True,
) -> dict:
    """Inspect schema, all action rows, episode coverage, and boundary images.

    Pixel sampling covers the first and last frame of every episode. It is not a
    claim to have decoded every frame. Missing/failing checks produce a failed
    receipt, including an explicit synthetic marker for fixture inputs.
    """
    path = Path(path).resolve()
    report = {
        "schema_version": 1, "kind": "dataset_inspection", "created_at": utc_now(),
        "dataset_path": str(path), "synthetic": synthetic, "status": "failed",
        "errors": [], "warnings": [], "frames": [], "episodes": [],
    }
    try:
        import h5py
        import numpy as np
    except ImportError as exc:
        report["errors"].append(f"Missing inspection dependency: {exc}")
        return report
    try:
        importlib.import_module("hdf5plugin")
        report["hdf5plugin"] = "available"
    except ImportError:
        report["hdf5plugin"] = "unavailable"
        report["warnings"].append("hdf5plugin is unavailable; filter-compressed frames may be unreadable")
    try:
        if not views or len(set(views)) != len(views) or image_size <= 0:
            raise ValueError("Views must be unique and nonempty; image_size must be positive")
        if expected_sha256 and not hash_file:
            raise ValueError("An expected SHA-256 requires whole-file hashing")
        initial_stat = path.stat()
        report["bytes"] = initial_stat.st_size
        report["dataset_sha256"] = file_sha256(path) if hash_file else None
        report["provenance_complete"] = hash_file
        if not hash_file:
            report["warnings"].append("Whole-file hashing skipped; unsuitable as an immutable training input receipt")
        if expected_sha256 and report["dataset_sha256"] != expected_sha256:
            raise ValueError("Dataset SHA-256 does not match the expected source")
        with h5py.File(path, "r") as handle:
            if bool(handle.attrs.get("synthetic", False)):
                report["synthetic"] = True
                if not synthetic:
                    report["warnings"].append("Input declares itself synthetic; receipt marked synthetic automatically")
            required = {"action", "ep_offset", "ep_len", *views}
            missing = required - set(handle)
            if missing:
                raise ValueError(f"Missing HDF5 columns: {sorted(missing)}")
            report["columns"] = {}
            for name in sorted(handle):
                link = handle.get(name, getlink=True)
                entry = {"link_type": type(link).__name__}
                item = handle[name]
                if isinstance(item, h5py.Dataset):
                    entry.update(shape=list(item.shape), dtype=str(item.dtype))
                    if item.ndim and item.id.get_create_plist().get_nfilters():
                        entry["filter_ids"] = [item.id.get_create_plist().get_filter(i)[0]
                                               for i in range(item.id.get_create_plist().get_nfilters())]
                if isinstance(link, h5py.ExternalLink):
                    entry["external_file"] = link.filename
                    report["errors"].append(f"External link requires a separately hashed companion manifest: {name}")
                report["columns"][name] = entry
            actions = handle["action"]
            if actions.ndim != 2 or not np.issubdtype(actions.dtype, np.floating):
                raise ValueError("action must have shape (frames, dimensions) with floating dtype")
            count, width = actions.shape
            if count < 1 or width < 1 or (action_dim is not None and width != action_dim):
                raise ValueError(f"Unexpected action shape {actions.shape}; expected width {action_dim}")
            offsets = _episode_vector(handle["ep_offset"][:], "ep_offset", np)
            lengths = _episode_vector(handle["ep_len"][:], "ep_len", np)
            if len(offsets) == 0 or len(offsets) != len(lengths):
                raise ValueError("Episode offsets and lengths must have equal nonzero length")
            if (offsets < 0).any() or (lengths <= 0).any():
                raise ValueError("Episode offsets must be nonnegative and lengths positive")
            # Upstream releases may repeat per-episode metadata on every row.
            unique = np.unique(offsets)
            canonical = []
            for start in unique:
                declared = np.unique(lengths[offsets == start])
                if len(declared) != 1:
                    raise ValueError(f"Conflicting episode lengths at offset {start}")
                canonical.append((int(start), int(declared[0])))
            expected_start = 0
            for index, (start, length) in enumerate(canonical):
                if start != expected_start or start + length > count:
                    raise ValueError(f"Episode gap, overlap, or out-of-bounds range at offset {start}")
                report["episodes"].append({"episode_id": f"episode_{index:05d}",
                    "offset": start, "length": length,
                    "identity_source": "canonical_ep_offset_order"})
                expected_start = start + length
            if expected_start != count:
                raise ValueError("Episode ranges do not cover every action/frame row")
            for name in ("step_idx", "episode_idx", "ep_idx"):
                if name not in handle:
                    continue
                values = _episode_vector(handle[name][:], name, np)
                if len(values) != count:
                    raise ValueError(f"{name} must have one value per frame")
                identifiers = []
                for episode in report["episodes"]:
                    start, length = episode["offset"], episode["length"]
                    chunk = values[start:start + length]
                    if name == "step_idx":
                        if not np.array_equal(chunk, np.arange(length)):
                            raise ValueError("step_idx does not match episode-relative frame indices")
                    else:
                        if not np.all(chunk == chunk[0]):
                            raise ValueError(f"{name} changes within a declared episode")
                        episode[name] = int(chunk[0])
                        identifiers.append(int(chunk[0]))
                if name != "step_idx" and len(set(identifiers)) != len(identifiers):
                    raise ValueError(f"{name} reuses an ID across distinct episode ranges")
            invalid_rows = 0
            minimum, maximum = np.inf, -np.inf
            for start in range(0, count, 65536):
                batch = np.asarray(actions[start:start + 65536])
                valid = np.isfinite(batch).all(axis=1)
                invalid_rows += int((~valid).sum())
                if valid.any():
                    minimum, maximum = min(minimum, float(batch[valid].min())), max(maximum, float(batch[valid].max()))
            report["actions"] = {"frames": count, "dimensions": width, "nonfinite_rows": invalid_rows,
                                 "minimum": float(minimum) if np.isfinite(minimum) else None,
                                 "maximum": float(maximum) if np.isfinite(maximum) else None}
            if invalid_rows:
                report["errors"].append(f"Found {invalid_rows} nonfinite action rows; terminal-row policy must be resolved before training")
            for view in views:
                images = handle[view]
                hwc = images.shape == (count, image_size, image_size, 3)
                chw = images.shape == (count, 3, image_size, image_size)
                if images.dtype != np.uint8 or not (hwc or chw):
                    raise ValueError(f"Invalid image shape/dtype for {view}: {images.shape}, {images.dtype}")
                for episode in report["episodes"]:
                    start, length = episode["offset"], episode["length"]
                    for local in sorted({0, length - 1}):
                        rgb = np.asarray(images[start + local])
                        if chw:
                            rgb = np.moveaxis(rgb, 0, -1)
                        rgb = np.ascontiguousarray(rgb)
                        report["frames"].append({"episode_id": episode["episode_id"],
                            "frame_index_episode": local, "frame_index_global": start + local,
                            "camera_view": view, "image_width": image_size, "image_height": image_size,
                            "image_sha256": hashlib.sha256(rgb.tobytes()).hexdigest(),
                            "hash_encoding": "contiguous_RGB_uint8_HWC"})
            report["episode_count"] = len(canonical)
            report["decoded_sample_count"] = len(report["frames"])
            report["pixel_validation_scope"] = "first_and_last_frame_per_episode_per_view"
        final_stat = path.stat()
        if (initial_stat.st_size, initial_stat.st_mtime_ns, initial_stat.st_ino) != (final_stat.st_size, final_stat.st_mtime_ns, final_stat.st_ino):
            raise ValueError("Dataset changed during inspection")
        report["status"] = "passed" if not report["errors"] else "failed"
    except (OSError, ValueError, KeyError, TypeError, RuntimeError) as exc:
        report["errors"].append(f"{type(exc).__name__}: {exc}")
    return report
