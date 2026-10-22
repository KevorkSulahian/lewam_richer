"""Immutable Square specialist experiment contracts; no Torch or Modal imports."""
from pathlib import Path
import hashlib
import json
import numpy as np
from .transforms import stable_seed

RUN_ID = 'square-from-scratch-20261022-v1'
DATASET_REPO = 'amandlek/robomimic'
DATASET_REVISION = '74fa018461f479cd9fd15b924a16103012096203'
DATASET_FILE = 'v1.5/square/ph/demo_v15.hdf5'
DATASET_SHA256 = '3d9d6cadfa9395c5b368c029582dd73f1d4f699c1d82f78f0875e9bded61e596'
FIT_SEED = 42
SPLIT_SEED = 20261022
PASSES = 120
BATCH_SIZE = 64
FLOW_SEEDS = (70007, 170007)
ARMS = ('vanilla', 'location')
TARGET_NAMES = ('eef_to_nut_x', 'eef_to_nut_y', 'eef_to_nut_z',
                'peg_to_nut_x', 'peg_to_nut_y', 'peg_to_nut_z',
                'nut_rotation_col0_x', 'nut_rotation_col0_y', 'nut_rotation_col0_z',
                'nut_rotation_col1_x', 'nut_rotation_col1_y', 'nut_rotation_col1_z')


def array_hash(value):
    return hashlib.sha256(np.ascontiguousarray(value).tobytes()).hexdigest()


def output_root(storage):
    return Path(storage) / 'results/rich_supervision/modal' / RUN_ID


def prepared_root(storage):
    return Path(storage) / 'square' / RUN_ID / 'prepared_v2'


def policy_name(arm):
    if arm not in ARMS:
        raise ValueError('Undeclared Square arm')
    return f'square_{arm}_{RUN_ID}'


def epoch_order(count, epoch):
    if count < 1 or not 0 <= epoch < PASSES:
        raise ValueError('Invalid full-pass schedule')
    return np.random.default_rng(stable_seed(FIT_SEED, epoch, 'square-full-pass')).permutation(count)


def geometry_target(nut_position, peg_position, eef_position, nut_rotation, peg_rotation):
    nut, peg, eef = (np.asarray(x, dtype=np.float64) for x in (nut_position, peg_position, eef_position))
    rn, rp = (np.asarray(x, dtype=np.float64).reshape(3, 3) for x in (nut_rotation, peg_rotation))
    relative = rp.T @ rn
    value = np.concatenate([(nut-eef)/.1, rp.T @ (nut-peg)/.1, relative[:, 0], relative[:, 1]]).astype(np.float32)
    if value.shape != (12,) or not np.isfinite(value).all():
        raise ValueError('Invalid Square geometry target')
    return value


def require_partition(split, ids, partition):
    from .splits import validate_split
    validate_split(split)
    if partition not in ('train', 'validation', 'test'):
        raise ValueError('Unknown partition')
    if len(ids) != len(set(ids)) or not set(ids) <= set(split['partitions'][partition]):
        raise ValueError('Disallowed or duplicate Square episodes')


def primary_protocol():
    return dict(run_id=RUN_ID, fit_seed=FIT_SEED, passes=PASSES, batch_size=BATCH_SIZE,
                arms=list(ARMS), flow_seeds=list(FLOW_SEEDS), split_counts=dict(train=120, validation=30, test=50),
                selection='fixed pass120 endpoint; pass30/60/90 are learning diagnostics, never rollout-selected',
                test_access='Square-only final inference after both fits and independent weight/data checks pass',
                resource_proxy_bound_usd_not_invoice=80,
                limits_seconds=dict(preparation=5400, preflight=900, policy_smoke=300, fit_each=28800,
                                    evaluation_each=1800, cpu_verification=600, controller=86400))
