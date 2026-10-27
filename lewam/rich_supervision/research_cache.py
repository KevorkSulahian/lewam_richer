"""Deterministic TRAIN-only feature-cache contracts and target definitions."""
from __future__ import annotations

from pathlib import Path
import json

import numpy as np

from .provenance import file_sha256
from .research_program import adaptation_split, coverage_inventory
from .splits import content_hash
from .square import DATASET_SHA256
from .square_corrections import CONFIG_SHA, SOURCE_SHA

VERSION = 'lewam-information-cache-v2'
RSS = 'results/rich_supervision/modal/rss-progress-20261024-v1/collection-v1'
SOURCE = 'checkpoints/square_vanilla_square-from-scratch-20261022-v1'
STAGE_NAMES = ('ungrasped', 'grasped', 'raised', 'on_peg')
FEATURE_DEFINITIONS = {
    'trunk_mean': 'current history image; mean over 7x7 cells per ResNet channel',
    'trunk_grid_2x2': 'current history image; adaptive average pool to 2x2, row-major cells then channels',
    'keypoint_mean': 'current history image; mean over 7x7 cells per keypoint-map channel',
    'keypoint_maps': 'current history image; flattened channel,y,x keypoint maps',
    'preprojector': 'current history image; ordered 32 x/y keypoint coordinates',
    'latent': 'current history image; projected visual embedding',
    **{f'transformer_{i}': f'current history token after transformer block {i}; last fixed-noise solver invocation'
       for i in range(4)},
    'privileged_state': 'saved packed simulator state at the current step; privileged diagnostic only',
}


def causal_target_labels(start, read_scene):
    """Bind geometry and stage to t, and the persistence baseline to t-1."""
    if type(start) is not int or start < 0:
        raise ValueError('Nonnegative integer timestep required')
    previous = read_scene(max(0, start-1))
    current = read_scene(start)
    geometry, grasp, raised, on_peg = current
    return dict(geometry=geometry, previous_geometry=previous[0],
                stage=stage_index(grasp=grasp, raised=raised, on_peg=on_peg))


def evenly_spaced_starts(length, count=12):
    if type(length) is not int or length < 12 or type(count) is not int or count < 1:
        raise ValueError('Invalid window population')
    maximum = length-6
    values = np.linspace(0, maximum, min(count, maximum+1))
    starts = np.unique(np.rint(values).astype(np.int64)).tolist()
    if not starts or starts[-1] > maximum:
        raise ValueError('Window lacks a causal future frame')
    return [int(v) for v in starts]


def stage_index(*, grasp, raised, on_peg):
    flags = np.asarray([grasp, raised, on_peg])
    if flags.shape != (3,) or flags.dtype != bool:
        raise ValueError('Native stage flags must be boolean')
    return 3 if on_peg else 2 if raised else 1 if grasp else 0


def previous_rows(values, steps):
    values, steps = np.asarray(values), np.asarray(steps)
    if values.ndim != 2 or steps.shape != (len(values),) or not np.issubdtype(steps.dtype, np.integer):
        raise ValueError('Expected a target matrix and causal steps')
    previous = np.empty_like(values)
    for i, step in enumerate(steps):
        if step < 0 or (not i and step != 0) or (i and step <= steps[i-1]):
            raise ValueError('Case rows must start at zero and use increasing causal steps')
        previous[i] = values[i-1] if step else (0 if values.dtype.kind == 'f' else values[i])
    return previous


def prepare_contract(root, *, mode='full'):
    root = Path(root)
    if mode not in {'full', 'smoke'}:
        raise ValueError('Unknown cache mode')
    original_path = root/'experiments/rich_supervision/evidence/modal/square-from-scratch-20261022-v1/preparation_v2/split.json'
    records_path = root/'experiments/rich_supervision/evidence/modal/rss-progress-20261024-v1/collection-v1/records.json'
    original = json.loads(original_path.read_text())
    records = json.loads(records_path.read_text())
    split = adaptation_split(original)
    coverage = coverage_inventory(records, original['partitions']['train'])
    inventory = {row['episode_id']: row for row in original['episodes']}
    selected = set(coverage['all_progress_success']['cases'])
    corrections = {}
    for record in records:
        if record['takeover_id'] not in selected:
            continue
        progress, = [row for row in record['pair'] if row['arm'] == 'progress']
        relative = f"{RSS}/{record['takeover_id']}_progress.npz"
        if progress['path'] != '/vol/lewam/'+relative or not progress['qualified_success']:
            raise ValueError('Unqualified or misplaced corrective source')
        corrections[record['takeover_id']] = dict(
            episode_id=record['episode_id'], case_id=record['takeover_id'],
            takeover_step=record['takeover_step'], length=progress['steps']+1,
            volume_path=relative, trace_sha256=progress['trace_sha256'],
            takeover_state_sha256=progress['takeover_state_sha256'],
            joint_success=record['takeover_id'] in set(coverage['joint_success']['cases']))
    windows = []
    for partition in ('fit', 'development', 'audit'):
        episodes = split['partitions'][partition]
        if mode == 'smoke':
            episodes = episodes[:1]
        for episode in episodes:
            row = inventory[episode]
            for step in evenly_spaced_starts(row['length']):
                windows.append(dict(partition=partition, source='ordinary', episode_id=episode,
                                    case_id=episode, step=step, length=row['length']))
            cases = sorted((case for case in corrections.values() if case['episode_id'] == episode),
                           key=lambda case: case['case_id'])
            if mode == 'smoke':
                cases = cases[:1]
            for case in cases:
                for step in evenly_spaced_starts(case['length']):
                    windows.append(dict(partition=partition, source='corrective', **{
                        k: case[k] for k in ('episode_id', 'case_id', 'takeover_step', 'length')}, step=step))
    expected = 3720 if mode == 'full' else None
    if expected is not None and len(windows) != expected:
        raise ValueError(f'Unexpected full cache population: {len(windows)}')
    identities = [(w['episode_id'], w['case_id'], w['step']) for w in windows]
    if len(identities) != len(set(identities)):
        raise ValueError('Duplicate cache identity')
    assets = {
        'lewam_best.pt': dict(volume_path=SOURCE+'/lewam_best.pt', sha256=SOURCE_SHA),
        'lewam_config.json': dict(volume_path=SOURCE+'/lewam_config.json', sha256=CONFIG_SHA),
        **{case['case_id']+'.npz': dict(volume_path=case['volume_path'], sha256=case['trace_sha256'])
           for case in corrections.values()},
    }
    result = dict(version=VERSION, run_id='lewam-information-diagnostic-20261028-v2', mode=mode,
        execution='local_only', cloud_jobs=0, paid_execution_authorized=False,
        policy_optimizer_updates=0, scored_rollouts=0, simulator_actions=0,
        dataset_sha256=DATASET_SHA256, split=split, coverage={k: v['count'] for k, v in coverage.items()},
        windows_per_source=12, windows=windows, corrections=corrections, assets=assets,
        fixed_noise_seed=20261027, batch_size=12, stage_names=list(STAGE_NAMES),
        feature_definitions=FEATURE_DEFINITIONS,
        preprocessing=dict(crop='center [11:213,11:213]', image_normalization='native ImageNet',
                           action_normalization='checkpoint statistics; cached action targets remain raw'),
        targets=dict(geometry='12D native Square relative geometry/orientation at the current state',
                     stage='exclusive ungrasped/grasped/raised/on_peg; raised requires native grasp and 4cm lift',
                     corrective_action='raw 7D action at the current corrective step'),
        limitations=['source pretraining saw all adaptation groups', 'local ordinary renderer is not historical pixel parity',
                     'readouts are not policy fits or task-success evidence'],
        inputs={str(path.relative_to(root)): file_sha256(path) for path in (original_path, records_path)})
    result['contract_sha256'] = content_hash({k: v for k, v in result.items() if k != 'contract_sha256'})
    return result


def verify_contract(contract, root, *, mode):
    if contract != prepare_contract(root, mode=mode):
        raise ValueError('Cache contract differs from the deterministic TRAIN-only scope')
