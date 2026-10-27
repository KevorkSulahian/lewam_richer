"""Scope/identity guards; synthetic fixtures do not establish native results."""
from copy import deepcopy
from pathlib import Path
import json

import numpy as np
import pytest

from lewam.rich_supervision.research_preflight import (
    prepare_contract, verify_contract, selected_starts, verify_assets, validate_trace, gradient_summary,
)
from lewam.rich_supervision.provenance import file_sha256

ROOT = Path(__file__).resolve().parents[2]


def test_scope_selects_only_fitting_source_and_no_paid_work():
    contract = prepare_contract(ROOT)
    audit = json.loads((ROOT/'experiments/rich_supervision/research_v2/local_audit_final.json').read_text())
    assert contract['episode_id'] in audit['adaptation_split']['partitions']['fit']
    assert contract['cloud_jobs'] == contract['policy_optimizer_updates'] == contract['probe_fits'] == 0
    assert contract['total_windows'] == 4 and contract['simulator_actions'] == 1
    assert contract['paid_execution_authorized'] is False
    verify_contract(contract,ROOT)


@pytest.mark.parametrize('field,value', [('episode_id','development_000'),('simulator_actions',2),
    ('paid_execution_authorized',True),('cloud_jobs',1)])
def test_modified_contract_cannot_run(field,value):
    contract = prepare_contract(ROOT); contract[field] = value
    with pytest.raises(ValueError): verify_contract(contract,ROOT)


def test_temporal_selection_includes_masked_terminal_and_first_history():
    assert selected_starts(127) == [0,121]
    assert selected_starts(218,80) == [81,212]
    for length,takeover in [(10,None),(20,18),(20,13)]:
        with pytest.raises(ValueError): selected_starts(length,takeover)


def test_asset_verification_rejects_corruption_before_native_execution(tmp_path):
    dataset = tmp_path/'dataset'; dataset.write_bytes(b'fixture dataset')
    checkpoint = tmp_path/'weights'; checkpoint.write_bytes(b'fixture weights')
    contract = dict(dataset_sha256=file_sha256(dataset),assets=dict(weights=dict(sha256=file_sha256(checkpoint))))
    assert verify_assets(contract,tmp_path,dataset)['weights']['bytes'] == 15
    checkpoint.write_bytes(b'changed')
    with pytest.raises(ValueError,match='Source hash mismatch'): verify_assets(contract,tmp_path,dataset)


def test_trace_layout_and_alignment_are_explicit():
    trace = dict(pixels=np.zeros((13,224,224,3),dtype=np.uint8),
                 actions=np.zeros((12,7)),states=np.zeros((12,45)))
    validate_trace(trace,dict(corrective_steps=12))
    wrong = dict(trace,pixels=trace['pixels'].transpose(0,3,1,2))
    with pytest.raises(ValueError): validate_trace(wrong,dict(corrective_steps=12))
    wrong = dict(trace,actions=np.zeros((11,7)))
    with pytest.raises(ValueError): validate_trace(wrong,dict(corrective_steps=12))


def test_gradient_guard_checks_every_used_parameter():
    torch = pytest.importorskip('torch')
    assert gradient_summary([None,torch.tensor([3.,4.])])['l2'] == 5
    for gradients in [[],[None],[torch.zeros(1)], [torch.ones(1),torch.tensor([float('nan')])]]:
        with pytest.raises(ValueError): gradient_summary(gradients)
