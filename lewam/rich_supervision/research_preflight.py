"""Small, TRAIN-only input contract for a local native plumbing check.

This module cannot submit cloud work. Saved Volume files may be read by the CLI.
The check creates no policy updates and is not an efficacy experiment.
"""
from pathlib import Path
import json

import numpy as np

from .provenance import file_sha256
from .square import DATASET_SHA256
from .square_corrections import SOURCE_SHA, CONFIG_SHA

VERSION = 'lewam-local-native-preflight-v1'
RSS = 'results/rich_supervision/modal/rss-progress-20261024-v1'
SOURCE = 'checkpoints/square_vanilla_square-from-scratch-20261022-v1'


def prepare_contract(root):
    root = Path(root)
    audit_path = root/'experiments/rich_supervision/research_v2/local_audit_final.json'
    records_path = root/'experiments/rich_supervision/evidence/modal/rss-progress-20261024-v1/collection-v1/records.json'
    split = json.loads(audit_path.read_text())['adaptation_split']
    rows = json.loads(records_path.read_text())
    eligible = sorted((r for r in rows if r['episode_id'] in split['partitions']['fit']
        and r['partition'] == 'train' and r.get('reset_success') and r.get('progress_success')
        and r.get('restoration_verified')), key=lambda r: r['takeover_id'])
    if not eligible:
        raise ValueError('No qualified corrective case in the fitting partition')
    row = eligible[0]
    progress, = [p for p in row['pair'] if p['arm'] == 'progress']
    trace_path = RSS+'/collection-v1/'+row['takeover_id']+'_progress.npz'
    if progress['path'] != '/vol/lewam/'+trace_path:
        raise ValueError('Saved trace location does not match the selected case')
    return dict(version=VERSION, run_id='lewam-local-native-preflight-20261027-v1',
        execution='local_only', cloud_jobs=0, paid_execution_authorized=False,
        dataset_sha256=DATASET_SHA256, episode_id=row['episode_id'], case_id=row['takeover_id'],
        takeover_step=row['takeover_step'], corrective_steps=progress['steps'],
        selection='lexicographically first joint-success case in adaptation fit; no outcomes optimized',
        split_sha256=split['sha256'], inputs={str(p.relative_to(root)): file_sha256(p) for p in (audit_path, records_path)},
        assets={
            'lewam_best.pt': dict(volume_path=SOURCE+'/lewam_best.pt', sha256=SOURCE_SHA),
            'lewam_config.json': dict(volume_path=SOURCE+'/lewam_config.json', sha256=CONFIG_SHA),
            'progress.npz': dict(volume_path=trace_path, sha256=progress['trace_sha256']),
        },
        ordinary_starts=['first', 'terminal_minus_5'],
        corrective_starts=['takeover_plus_1', 'terminal_minus_5'],
        total_windows=4, simulator_actions=1, policy_optimizer_updates=0,
        probe_fits=0, scored_rollouts=0, full_cache_extraction=False,
        maximum_execution_seconds=900, automatic_next_stage=False,
        simulator_check='one recorded TRAIN action, then exact saved-state restore; no success score',
        preprocessing='center crop [11:213,11:213], native ImageNet normalization; checkpoint action statistics',
        limitations=['single fitting episode; pretraining exposed', 'local renderer is not historical pixel parity',
                      'miniature native loader is not a full RSSExperiment/data-worker preflight',
                      'no persistent cloud readback or paid-worker parity is established'])


def verify_contract(contract, root):
    if contract != prepare_contract(root):
        raise ValueError('Contract differs from the exact saved TRAIN-only scope')


def selected_starts(length, takeover=None):
    if type(length) is not int or length < 12:
        raise ValueError('Insufficient sequence for the declared miniature windows')
    starts = [0 if takeover is None else takeover+1, length-6]
    if len(set(starts)) != 2 or not all(0 <= start <= length-6 for start in starts):
        raise ValueError('Selected windows must be distinct and cover a valid future frame')
    return starts


def verify_assets(contract, assets, dataset):
    paths = {'dataset': Path(dataset), **{name: Path(assets)/name for name in contract['assets']}}
    expected = {'dataset': contract['dataset_sha256'], **{k: v['sha256'] for k, v in contract['assets'].items()}}
    result = {}
    for name, path in paths.items():
        actual = file_sha256(path)
        if actual != expected[name]:
            raise ValueError(f'Source hash mismatch: {name}')
        result[name] = dict(path=str(path.resolve()), sha256=actual, bytes=path.stat().st_size)
    return result


def validate_trace(trace, contract):
    n = contract['corrective_steps']
    if trace['pixels'].shape != (n+1,224,224,3) or trace['pixels'].dtype != np.uint8:
        raise ValueError('Expected saved HWC uint8 RGB trace')
    if trace['actions'].shape != (n,7) or trace['states'].shape[0] != n:
        raise ValueError('Saved state/action/image alignment mismatch')
    if not np.isfinite(trace['actions']).all() or not np.isfinite(trace['states']).all():
        raise ValueError('Nonfinite recorded trace')


def gradient_summary(gradients):
    """All used gradients must be finite; at least one must be nonzero."""
    import torch
    values = [g for g in gradients if g is not None]
    if not values or not all(torch.isfinite(g).all() for g in values):
        raise ValueError('Missing or nonfinite native gradients')
    norm = sum(float(g.detach().double().square().sum()) for g in values)**.5
    if norm <= 0:
        raise ValueError('All native gradients are zero')
    return dict(l2=norm, used_parameters=len(values))
