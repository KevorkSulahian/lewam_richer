import pytest
import torch
from weight_space_repair.calibration_preparation import ExposureRegistry, temporal_pack, bias_oracle, require_disabled


def row(identity='a', partition='discovery', flow=2, exposures=None):
    return dict(id=identity, partition=partition, environment='square', environment_seed=1,
                flow_seed=flow, exposures=[] if exposures is None else exposures)


def test_initialization_cannot_leak_across_noise_draws():
    with pytest.raises(ValueError, match='crosses'):
        ExposureRegistry([row(), row('b', 'confirmation', 3)])


def test_confirmation_access_and_relabeling_fail():
    registry = ExposureRegistry([row(partition='confirmation')])
    with pytest.raises(PermissionError):
        registry.practice('a')
    with pytest.raises(ValueError, match='exposed'):
        ExposureRegistry([row(partition='confirmation', exposures=['diagnosis'])])


def test_pack_copies_and_scopes_evidence():
    registry = ExposureRegistry([row()])
    events = [dict(action_index=2, evidence_kind='hypothesis', trace_sha256='a'*64, description='possible loss')]
    pack = temporal_pack(registry, 'a', source_sha256='b'*64, events=events)
    events[0]['description'] = 'changed'
    assert pack['events'][0]['description'] == 'possible loss'
    assert pack['outcome_scope'] == 'generating policy only'
    with pytest.raises(ValueError):
        temporal_pack(registry, 'a', source_sha256='b'*64, events=[{**events[0], 'evidence_kind':'cause'}])


def test_oracle_restores_bits_without_mutating_source():
    state = {'bias':torch.tensor([1e-9, 2.0]), 'buffer':torch.tensor([3])}
    damaged, restored, receipt = bias_oracle(state, parameter='bias', index=0, amount=.25)
    assert not torch.equal(damaged['bias'], state['bias'])
    assert torch.equal(restored['bias'], state['bias'])
    assert state['bias'][0] == torch.tensor(1e-9)
    assert not receipt['native_behavior_qualified']
    assert not torch.equal(damaged['bias'] - torch.tensor([.25, 0]), state['bias'])


@pytest.mark.parametrize('amount', [0, float('nan'), float('inf'), 1e-50])
def test_invalid_or_ineffective_fault_rejected(amount):
    with pytest.raises(ValueError):
        bias_oracle({'bias':torch.tensor([1.0])}, parameter='bias', index=0, amount=amount)


def test_disabled_contract_is_not_execution_permission():
    contract = dict(status='prepared_disabled', execution_enabled=False, paid_cap_usd=0)
    assert require_disabled(contract)
    with pytest.raises(PermissionError):
        require_disabled({**contract, 'execution_enabled':True})
