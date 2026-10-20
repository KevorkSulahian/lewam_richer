"""Fixed checkpoint contract and paired counts for the familiar-start comparison."""
from pathlib import Path
import numpy as np
from .provenance import file_sha256

STUDY = 'staged-dense-seed7-20261020-v1'
CHECKPOINTS = {
    'frozen': 'f6656e2cddeaf3879bad42fffff585238f1896347b8a46ba0d4f76627ac4c7e0',
    'ordinary': '52176f829560d596aa3208efeaebde86d99b0beb327f39f6fafeb9de9f1e52a6',
    'staged': 'adb0deca6b44ea4bfcbb5cf9f5801bddfbb55fdcd737a5d120a25c0c417d6cfd',
}


def checkpoint_spec(arm):
    if arm not in CHECKPOINTS:
        raise ValueError('Only the three completed fixed checkpoints are allowed')
    return f'stage_{arm}_{STUDY}', CHECKPOINTS[arm]


def verify_checkpoint(storage: Path, arm: str):
    policy, expected = checkpoint_spec(arm)
    path = storage / 'checkpoints' / policy
    if file_sha256(path / 'lewam_best.pt') != expected:
        raise ValueError('Checkpoint differs from the predeclared final checkpoint')
    return policy, path, expected


def paired_counts(reference, candidate):
    a, b = np.asarray(reference), np.asarray(candidate)
    if a.dtype != bool or b.dtype != bool or a.shape != (20,) or b.shape != (20,):
        raise ValueError('Expected twenty ordered boolean outcomes from each policy')
    return {'both_success': int((a & b).sum()), 'both_failure': int((~a & ~b).sum()),
            'gained': int((~a & b).sum()), 'lost': int((a & ~b).sum()),
            'net': int(b.sum()) - int(a.sum()),
            'gained_indices': np.flatnonzero(~a & b).tolist(),
            'lost_indices': np.flatnonzero(a & ~b).tolist()}
