"""Offline contracts for the post-negative-result LeWAM research program.

This module submits no jobs and imports no training runtime. Preparation is not
compute authorization, and software availability is not an experimental result.
"""
from __future__ import annotations

from copy import deepcopy
import math
from pathlib import Path
import re

from .provenance import file_sha256
from .splits import content_hash, grouped_split, validate_split

VERSION = 'lewam-information-v2'
DEPLOYABLE_INPUTS = {'rgb', 'proprioception', 'depth', 'wrist_rgb'}
PRIVILEGED_INPUTS = {'object_pose', 'native_grasp', 'controller_phase', 'native_success'}
CACHE_FIELDS = ('dataset_sha256', 'checkpoint_sha256', 'encoder_config', 'preprocessing',
                'views', 'history_len', 'history_stride', 'feature_stage', 'input_fields',
                'split_sha256', 'normalization_sha256', 'source_revision', 'conditioning')
MODEL_OVERRIDES = {'z_dim', 'd_model', 'n_heads', 'depth', 'encoder_backbone', 'encoder_size',
                   'history_len', 'history_stride', 'num_states_pred', 'num_actions_pred',
                   'action_head', 'state_head', 'proj_hidden', 'sigreg_proj_dim'}
EXTENSION_DEFAULTS = dict(version=VERSION, pooling='native', keypoints=32, grid_size=1,
                          projector_norm='native', encoder_trainability='native',
                          sensor_dim=0, sensor_fusion='none', auxiliary_dim=0)


def finite_positive(value, name, *, zero=False):
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or (value < 0 if zero else value <= 0):
        raise ValueError(f'{name} must be finite and {"nonnegative" if zero else "positive"}')
    return value


def validate_variant(variant):
    if not re.fullmatch(r'[a-z][a-z0-9_]*', variant.get('id', '')):
        raise ValueError('Stable variant identifier required')
    if set(variant.get('model', {})) - MODEL_OVERRIDES:
        raise ValueError('Unknown model overrides')
    extension = dict(EXTENSION_DEFAULTS, **variant.get('extension', {}))
    if set(extension) != set(EXTENSION_DEFAULTS) or extension['version'] != VERSION:
        raise ValueError('Unknown extension configuration/version')
    if extension['pooling'] not in {'native', 'keypoints', 'average', 'grid'}:
        raise ValueError('Unsupported pooling')
    if extension['projector_norm'] not in {'native', 'layernorm'}:
        raise ValueError('Unsupported projector normalization')
    if extension['encoder_trainability'] not in {'native', 'frozen', 'last_block', 'full'}:
        raise ValueError('Unsupported encoder trainability')
    if extension['sensor_fusion'] not in {'none', 'concat', 'token_attention'}:
        raise ValueError('Unsupported sensor fusion')
    for field in ('keypoints', 'grid_size', 'sensor_dim', 'auxiliary_dim'):
        value = extension[field]
        if type(value) is not int or value < (0 if field.endswith('dim') else 1):
            raise ValueError(f'Invalid {field}')
    if extension['pooling'] != 'keypoints' and extension['keypoints'] != 32:
        raise ValueError('Keypoint count requires keypoint pooling')
    if extension['pooling'] != 'grid' and extension['grid_size'] != 1:
        raise ValueError('Grid size requires grid pooling')
    if (extension['sensor_dim'] == 0) != (extension['sensor_fusion'] == 'none'):
        raise ValueError('Sensor dimension and fusion must agree')
    fields = variant.get('deployment_inputs', ['rgb'])
    if not fields or len(set(fields)) != len(fields) or set(fields) - DEPLOYABLE_INPUTS - PRIVILEGED_INPUTS:
        raise ValueError('Unknown or duplicate deployment input')
    if set(fields) & PRIVILEGED_INPUTS and variant.get('claim_scope') != 'privileged_diagnostic':
        raise ValueError('Simulator fields cannot be declared deployable sensor evidence')
    return extension


def resolve_config(base, variant):
    """Keep the original config immutable; changed architecture gets its own identity."""
    extension = validate_variant(variant)
    cfg = deepcopy(base)
    cfg.update(variant.get('model', {}))
    for field in ('z_dim', 'd_model', 'n_heads', 'depth', 'history_len', 'history_stride',
                  'num_states_pred', 'num_actions_pred', 'fs', 'num_views'):
        if type(cfg.get(field)) is not int or cfg[field] <= 0:
            raise ValueError(f'Positive integer {field} required')
    if cfg['d_model'] % cfg['n_heads']:
        raise ValueError('Model width must be divisible by attention heads')
    if cfg['num_states_pred'] * cfg['fs'] > cfg['num_actions_pred']:
        raise ValueError('Action chunk must cover all world-model targets')
    if cfg.get('goal_type') != 'none':
        raise ValueError('Research v2 currently supports task completion, not goal planning')
    if (extension['pooling'] != 'native' or extension['projector_norm'] != 'native') and cfg['encoder_backbone'] not in {'resnet18dp', 'resnet18'}:
        raise ValueError('Experimental pooling currently requires the ResNet backbone')
    fields = variant.get('deployment_inputs', ['rgb'])
    if 'rgb' not in fields or set(fields) - {'rgb', 'proprioception'}:
        raise ValueError('This adapter currently supports RGB and optional proprioception only')
    if ('proprioception' in fields) != (extension['sensor_dim'] > 0):
        raise ValueError('Declared proprioception and configured sensor fusion must agree')
    views = cfg['num_views']
    tokens = extension['grid_size'] ** 2 if extension['pooling'] == 'grid' else 1
    cfg['num_views'] = views * tokens
    return dict(model=cfg, extension=extension, physical_views=views, tokens_per_view=tokens,
                deployment_inputs=variant.get('deployment_inputs', ['rgb']),
                claim_scope=variant.get('claim_scope', 'sensor_available'),
                architecture_sha256=content_hash(dict(model=cfg, extension=extension, deployment_inputs=fields, physical_views=views)))


def matched_pair(base, variant, supervision, *, seed=7):
    if supervision not in {'corrections', 'geometry', 'semantic', 'distillation'}:
        raise ValueError('Choose one information source per pair')
    variant = deepcopy(variant)
    if supervision == 'geometry':
        variant.setdefault('extension', {})['auxiliary_dim'] = 12
    resolved = resolve_config(base, variant)
    common = dict(version=VERSION, variant_id=variant['id'], seed=seed, **resolved,
                  optimization_status='schedule_must_be_profiled_and_locked',
                  evaluation_partition='development', paid_execution_authorized=False)
    return [dict(common, arm='ordinary', supervision='none'),
            dict(common, arm='rich', supervision=supervision)]


def cache_identity(metadata):
    missing = set(CACHE_FIELDS) - set(metadata)
    if missing:
        raise ValueError(f'Missing cache provenance: {sorted(missing)}')
    for field in ('dataset_sha256', 'checkpoint_sha256', 'split_sha256', 'normalization_sha256'):
        if not re.fullmatch('[0-9a-f]{64}', metadata[field]):
            raise ValueError(f'Invalid {field}')
    if any(type(metadata[field]) is not int or metadata[field] < 1 for field in ('history_len', 'history_stride')):
        raise ValueError('Positive causal history required')
    if not metadata['views'] or not metadata['input_fields'] or not metadata['feature_stage'] or not metadata['source_revision']:
        raise ValueError('Incomplete cache identity')
    fields = set(metadata['input_fields'])
    conditioning = metadata['conditioning']
    allowed = DEPLOYABLE_INPUTS | PRIVILEGED_INPUTS | {'past_actions', 'candidate_actions'}
    if fields - allowed or conditioning not in {'observations_only', 'deployment_fixed_noise', 'privileged_diagnostic', 'action_conditioned_diagnostic'}:
        raise ValueError('Unknown or target-leaking feature conditioning')
    if fields & PRIVILEGED_INPUTS and conditioning != 'privileged_diagnostic':
        raise ValueError('Privileged features require explicit diagnostic conditioning')
    if 'candidate_actions' in fields and conditioning != 'action_conditioned_diagnostic':
        raise ValueError('Action-conditioned world probes are diagnostic only')
    if metadata['feature_stage'].startswith('transformer') and conditioning == 'observations_only':
        raise ValueError('Transformer probes must declare fixed-noise deployment or diagnostic conditioning')
    return content_hash({key: metadata[key] for key in CACHE_FIELDS})


def adaptation_split(original, *, seed=20261027):
    """Keep original TRAIN duplicate groups intact; never open legacy held-out data."""
    validate_split(original)
    allowed = set(original['partitions']['train'])
    records = [row for row in original['episodes'] if row['episode_id'] in allowed]
    n = len(records)
    if n < 10:
        raise ValueError('At least ten TRAIN episodes required')
    held = n // 5
    result = grouped_split(records, original['dataset_sha256'], seed=seed,
                           counts=dict(fit=n-2*held, development=held, audit=held))
    result['parent_split_sha256'] = original['sha256']
    result['source_pretraining_exposure'] = 'All groups may have been seen by the existing pretrained source'
    result['sha256'] = content_hash({k: v for k, v in result.items() if k != 'sha256'})
    validate_split(result)
    return result


def verify_frozen_paper(root, freeze):
    """Validate all candidate bytes, not only the PDF. No historical receipt rewrites."""
    root = Path(root).resolve()
    for name, digest in freeze['sources'].items():
        path = (root / name).resolve()
        if not path.is_relative_to(root) or file_sha256(path) != digest:
            raise ValueError(f'Step 1 artifact changed: {name}')
    return dict(status='verified_frozen_negative_result', candidate_commit=freeze['candidate_commit'],
                pdf_sha256=freeze['pdf_sha256'], files=len(freeze['sources']))


def coverage_inventory(records, train_ids):
    allowed, seen = set(train_ids), set()
    selected = dict(joint_success=[], all_progress_success=[], progress_only=[])
    starts = {key: set() for key in selected}
    for record in records:
        episode = record['episode_id']
        identity = record['takeover_id']
        if episode not in allowed or identity in seen or record.get('partition') != 'train':
            raise ValueError('Non-TRAIN or duplicate takeover')
        seen.add(identity)
        if not record['pair']:
            continue
        pair = {row['arm']: row for row in record['pair']}
        if len(record['pair']) != 2 or set(pair) != {'reset', 'progress'}:
            raise ValueError('Incomplete paired source')
        if record.get('restoration_verified') is not True or any(pair['reset'][key] != pair['progress'][key] for key in ('takeover_state_sha256', 'takeover_rgb_sha256')):
            raise ValueError('Paired takeover restoration/identity mismatch')
        reset, progress = (pair[key]['qualified_success'] for key in ('reset', 'progress'))
        if type(reset) is not bool or type(progress) is not bool:
            raise ValueError('Explicit qualified-success flags required')
        for key, keep in [('joint_success', reset and progress), ('all_progress_success', progress),
                          ('progress_only', progress and not reset)]:
            if keep:
                selected[key].append(identity)
                starts[key].add(episode)
    return {key: dict(cases=sorted(values), count=len(values), distinct_episodes=len(starts[key]))
            for key, values in selected.items()}


def cost_estimate(profile, scope):
    """User-supplied prices and measured seconds; unknown inputs stay unknown."""
    names = ('preflight', 'preparation', 'fit', 'evaluation', 'reporting')
    rows = []
    for name in names:
        count = scope.get(name, 0)
        if type(count) is not int or count < 0:
            raise ValueError('Nonnegative integer work counts required')
        if not count:
            continue
        item = profile.get(name)
        if item is None:
            rows.append(dict(kind=name, count=count, estimated_usd=None))
            continue
        seconds = finite_positive(item['seconds_per_unit'], 'seconds_per_unit')
        rate = finite_positive(item['usd_per_hour'], 'usd_per_hour', zero=True)
        if not item.get('measurement_source') or not item.get('price_checked_at'):
            raise ValueError('Timing provenance and price date required')
        rows.append(dict(kind=name, count=count, estimated_usd=count*seconds*rate/3600,
                         measurement_source=item['measurement_source'], price_checked_at=item['price_checked_at']))
    overhead = profile.get('storage_startup_egress_usd')
    if overhead is not None:
        finite_positive(overhead, 'overhead', zero=True)
    fraction = finite_positive(scope.get('contingency_fraction', .25), 'contingency', zero=True)
    known = all(row['estimated_usd'] is not None for row in rows) and overhead is not None
    total = (sum(row['estimated_usd'] for row in rows)+overhead)*(1+fraction) if known else None
    return dict(items=rows, storage_startup_egress_usd=overhead, contingency_fraction=fraction,
                estimated_total_usd=total, estimate_complete=known, invoice=False,
                paid_execution_authorized=False)


def screen_candidates(rows):
    """A deterministic development-only shortlist, never a submission/launch decision."""
    by_family, seen = {}, set()
    for row in rows:
        if row['id'] in seen:
            raise ValueError('Duplicate candidate')
        seen.add(row['id'])
        if row.get('partition') != 'development':
            raise ValueError('Opened confirmation must not select candidates')
        for field in ('ordinary_success', 'rich_success'):
            value = finite_positive(row[field], field, zero=True)
            if value > 1:
                raise ValueError('Success must be a fraction')
        if row.get('integrity_passed') is not True or row.get('stage_regression_check_passed') is not True:
            continue
        cost = finite_positive(row['estimated_replication_usd'], 'replication cost', zero=True)
        if row['rich_success']-row['ordinary_success'] >= .05-1e-12:
            by_family.setdefault(row['family'], []).append(dict(row, estimated_replication_usd=cost))
    return {family: sorted(items, key=lambda r: (-(r['rich_success']-r['ordinary_success']),
             -r['rich_success'], r['estimated_replication_usd'], r['id']))[:2]
            for family, items in sorted(by_family.items())}
