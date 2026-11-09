"""Preparation-only calibration primitives; never construct inference or training."""
from __future__ import annotations

import copy
import math


class ExposureRegistry:
    """Initialization-level exclusion also prevents leakage across flow seeds."""
    def __init__(self, rows):
        self.rows = copy.deepcopy(rows)
        self.by_id = {}
        partitions = {}
        for row in self.rows:
            identity = row['id']
            if identity in self.by_id:
                raise ValueError('duplicate case identity')
            if row['partition'] not in {'discovery', 'development', 'confirmation'}:
                raise ValueError('unknown partition')
            if not isinstance(row['exposures'], list):
                raise ValueError('explicit exposure history required')
            if type(row['environment_seed']) is not int or type(row['flow_seed']) is not int:
                raise ValueError('integer seeds required')
            key = (row['environment'], row['environment_seed'])
            if key in partitions and partitions[key] != row['partition']:
                raise ValueError('initialization crosses partitions')
            partitions[key] = row['partition']
            if row['partition'] == 'confirmation' and row['exposures']:
                raise ValueError('exposed confirmation case')
            self.by_id[identity] = row

    def practice(self, identity):
        row = self.by_id[identity]
        if row['partition'] == 'confirmation':
            raise PermissionError('confirmation excluded from practice')
        return copy.deepcopy(row)


def temporal_pack(registry, identity, *, source_sha256, events):
    """Validate provenance and distinguish observed events from causal hypotheses."""
    case = registry.practice(identity)
    if len(source_sha256) != 64 or any(c not in '0123456789abcdef' for c in source_sha256):
        raise ValueError('checkpoint SHA256 required')
    previous = -1
    for event in events:
        if type(event['action_index']) is not int or event['action_index'] < previous:
            raise ValueError('events must be chronologically ordered')
        previous = event['action_index']
        if event['evidence_kind'] not in {'observation', 'hypothesis'}:
            raise ValueError('explicit evidence kind required')
        if not event.get('trace_sha256') or not event.get('description'):
            raise ValueError('trace provenance and description required')
    return dict(case=case, generating_checkpoint_sha256=source_sha256,
                outcome_scope='generating policy only', events=copy.deepcopy(events),
                action_semantics='flow output is a generation update, not physical velocity',
                visual_delivery='schema only; no image attachment supplied')


def bias_oracle(state, *, parameter, index, amount):
    """Evaluator-private exact restoration; subtracting an FP32 delta can lose bits.

    The original scalar is retained privately and restored by assignment. This
    is an oracle for a known fault, not an editor discovery or behavioral result.
    """
    import torch
    if not math.isfinite(amount) or amount == 0:
        raise ValueError('finite nonzero bias required')
    tensor = state[parameter]
    if tensor.ndim != 1 or type(index) is not int or not 0 <= index < tensor.numel():
        raise ValueError('valid one-dimensional bias coordinate required')
    if not tensor.is_floating_point() or not torch.isfinite(tensor).all():
        raise ValueError('finite floating bias required')
    damaged = {name: value.clone() for name, value in state.items()}
    damaged[parameter][index] += amount
    if not torch.isfinite(damaged[parameter]).all() or torch.equal(damaged[parameter], tensor):
        raise ValueError('fault overflowed or rounded to identity')
    restored = {name: value.clone() for name, value in damaged.items()}
    restored[parameter][index] = tensor[index]
    assert all(torch.equal(restored[name], value) for name, value in state.items())
    return damaged, restored, dict(parameter=parameter, index=index, amount=amount,
        exact_tensor_restoration=True, native_behavior_qualified=False,
        private_to_evaluator=True, restoration='assign retained original scalar')


def require_disabled(contract):
    if contract.get('execution_enabled') is not False or contract.get('status') != 'prepared_disabled':
        raise PermissionError('preparation contract must remain disabled')
    if contract.get('paid_cap_usd') != 0:
        raise ValueError('preparation has zero paid budget')
    return True
