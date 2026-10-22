"""Strict offline semantic targets. No model download or teacher imports."""
from pathlib import Path
import hashlib
import json
import os
import shutil
import tempfile
import numpy as np
from .provenance import atomic_json, file_sha256


def identity_key(row):
    required = {'dataset_sha256', 'split_sha256', 'partition', 'episode_id',
                'frame_index_episode', 'camera_view', 'source_rgb_sha256',
                'crop_bank_sha256', 'crop_index', 'crop_top_left', 'crop_size',
                'crop_rgb_sha256', 'preprocessing_sha256', 'teacher_revision',
                'teacher_weights_sha256', 'runtime_sha256', 'precision', 'dimension'}
    if set(row) != required or row['partition'] not in {'train', 'validation'}:
        raise ValueError('Incomplete identity or forbidden partition')
    if row['precision'] not in {'bfloat16', 'float32'} or row['dimension'] != 768:
        raise ValueError('Unsupported teacher numeric contract')
    return hashlib.sha256(json.dumps(row, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()).hexdigest()


def validate_rows(rows, split, partition):
    if partition not in {'train', 'validation'} or not rows:
        raise ValueError('Empty or forbidden cache partition')
    keys = [identity_key(row) for row in rows]
    if len(set(keys)) != len(keys):
        raise ValueError('Duplicate teacher identities')
    allowed = set(split['partitions'][partition])
    if any(row['partition'] != partition or row['episode_id'] not in allowed
           or row['split_sha256'] != split['sha256']
           or row['dataset_sha256'] != split['dataset_sha256'] for row in rows):
        raise ValueError('Teacher split/source mismatch')
    return keys


def validate_vectors(vectors, rows):
    vectors = np.asarray(vectors)
    if vectors.dtype != np.float32 or vectors.shape != (len(rows), 768) or not np.isfinite(vectors).all():
        raise ValueError('Invalid teacher vector dtype, shape or values')
    if not np.allclose(np.linalg.norm(vectors, axis=1), 1., rtol=0., atol=2e-3):
        raise ValueError('Teacher vectors are not unit normalized')


def write_shard(path, rows, vectors, split, partition):
    """Publish a complete directory atomically; never overwrite earlier evidence."""
    path = Path(path)
    keys = validate_rows(rows, split, partition)
    validate_vectors(vectors, rows)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        raise FileExistsError(path)
    temporary = Path(tempfile.mkdtemp(prefix='.' + path.name, dir=path.parent))
    try:
        np.save(temporary / 'vectors.npy', vectors, allow_pickle=False)
        atomic_json(temporary / 'rows.json', rows)
        atomic_json(temporary / 'manifest.json', dict(schema_version=1, partition=partition,
            row_count=len(rows), identity_keys=keys, coverage='explicit_smoke_subset_not_full_population',
            files={name: file_sha256(temporary / name) for name in ('rows.json', 'vectors.npy')}))
        os.rename(temporary, path)
    finally:
        if temporary.exists():
            shutil.rmtree(temporary)


def read_shard(path, expected_rows, split, partition):
    path = Path(path)
    expected = validate_rows(expected_rows, split, partition)
    manifest = json.loads((path / 'manifest.json').read_text())
    if manifest['partition'] != partition or manifest['identity_keys'] != expected or manifest['row_count'] != len(expected):
        raise ValueError('Stale or incomplete teacher shard')
    if set(manifest['files']) != {'rows.json', 'vectors.npy'}:
        raise ValueError('Invalid teacher shard manifest')
    for name, digest in manifest['files'].items():
        if file_sha256(path / name) != digest:
            raise ValueError('Teacher shard checksum mismatch')
    rows = json.loads((path / 'rows.json').read_text())
    if rows != expected_rows:
        raise ValueError('Teacher source/crop/model identity mismatch')
    vectors = np.load(path / 'vectors.npy', mmap_mode='r', allow_pickle=False)
    validate_vectors(vectors, rows)
    return vectors
