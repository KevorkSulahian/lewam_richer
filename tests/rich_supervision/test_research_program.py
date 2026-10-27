from copy import deepcopy
import json
from pathlib import Path

import numpy as np
import pytest

from lewam.rich_supervision.research_program import (
    adaptation_split, cache_identity, cost_estimate, matched_pair, resolve_config,
    screen_candidates, validate_variant, verify_frozen_paper,
)
from lewam.rich_supervision.research_probes import (
    classification_metrics, evaluate_classification, evaluate_features, fit_mlp, predict,
    representation_summary, validate_cache,
)
from lewam.rich_supervision.provenance import file_sha256
from lewam.rich_supervision.splits import grouped_split
from scripts.rich.research_program import audit, probe, write_new

ROOT = Path(__file__).resolve().parents[2]
PROGRAM = ROOT/'experiments/rich_supervision/research_v2'


def base():
    return json.loads((PROGRAM/'base_model.json').read_text())


def split():
    rows = [dict(episode_id=f'demo_{i}', initial_state_sha256=str(i//2), initial_rgb_sha256=str(i//2), trajectory_sha256=str(i)) for i in range(40)]
    return adaptation_split(grouped_split(rows, 'a'*64, counts=dict(train=30, validation=6, test=4)))


def synthetic_cache():
    s = split()
    rng = np.random.default_rng(13)
    ids = np.asarray([e for group in s['partitions'].values() for e in group for _ in range(4)])
    x = rng.normal(size=(len(ids), 4)); y = np.stack([2*x[:, 0]-x[:, 1], x[:, 2]], axis=1)
    return s, dict(features=x, targets=y, valid=np.ones(y.shape, bool), episode_ids=ids,
                   case_ids=ids.copy(), steps=np.tile(np.arange(4), len(ids)//4))


def metadata(s):
    value = dict(dataset_sha256='a'*64, checkpoint_sha256='b'*64, split_sha256=s['sha256'],
        normalization_sha256='c'*64, encoder_config=dict(backbone='synthetic'),
        preprocessing=dict(crop='center'), views=['scene'], history_len=2, history_stride=1,
        feature_stage='latent', input_fields=['rgb'], source_revision='synthetic-fixture', conditioning='observations_only')
    value['cache_key'] = cache_identity(value)
    return value


def test_real_registry_audit_preserves_negative_paper_and_identifies_unused_coverage():
    result = audit()
    assert result['frozen_step_1']['status'] == 'verified_frozen_negative_result'
    assert result['coverage']['joint_success']['count'] == 131
    assert result['coverage']['progress_only']['count'] == 59
    assert result['coverage']['all_progress_success']['count'] == 190
    assert result['native_preflight']['status'] == 'passed_local_native_preflight'
    assert result['native_preflight']['simulator_actions'] == 1
    assert result['new_cloud_submissions'] == result['new_policy_fits'] == 0


def test_matched_pairs_cannot_attribute_sensor_or_architecture_differences_to_labels():
    original = base(); before = deepcopy(original)
    variant = dict(id='sensor', extension=dict(sensor_dim=16, sensor_fusion='token_attention'), deployment_inputs=['rgb','proprioception'])
    ordinary, rich = matched_pair(original, variant, 'geometry')
    assert original == before
    assert {k:v for k,v in ordinary.items() if k not in {'arm','supervision'}} == {k:v for k,v in rich.items() if k not in {'arm','supervision'}}
    assert ordinary['architecture_sha256'] == rich['architecture_sha256']
    assert not ordinary['paid_execution_authorized']
    assert resolve_config(original, dict(id='grid', extension=dict(pooling='grid', grid_size=2)))['model']['num_views'] == 4


def test_configuration_rejects_incompatible_heads_unknown_flags_and_privileged_claims():
    for variant in [dict(id='x', model=dict(d_model=193)), dict(id='x', model=dict(num_states_pred=3)),
                    dict(id='x', model=dict(typo=True)), dict(id='x', deployment_inputs=['rgb','native_success']),
                    dict(id='x', extension=dict(sensor_dim=16)), dict(id='x', model=dict(encoder_backbone='dinov3'), extension=dict(pooling='grid'))]:
        with pytest.raises(ValueError): resolve_config(base(), variant)
    validate_variant(dict(id='oracle', deployment_inputs=['object_pose'], claim_scope='privileged_diagnostic'))


def test_adaptation_split_does_not_split_duplicate_groups_or_use_old_test():
    s = split()
    for group in s['groups']:
        assert sum(bool(set(group)&set(ids)) for ids in s['partitions'].values()) == 1
    assert s == split()
    assert 'seen' in s['source_pretraining_exposure']


def test_cache_identity_changes_with_each_input_that_can_invalidate_features():
    s = split(); m = metadata(s)
    changes = dict(checkpoint_sha256='d'*64, preprocessing=dict(crop='random'), views=['wrist'],
                   history_len=4, history_stride=2, feature_stage='trunk', input_fields=['rgb','proprioception'],
                   encoder_config=dict(backbone='new'), source_revision='new')
    for key, value in changes.items():
        assert cache_identity(dict(m, **{key:value})) != m['cache_key']
    with pytest.raises(ValueError): cache_identity({})
    with pytest.raises(ValueError): cache_identity(dict(m,input_fields=['future_rgb']))
    with pytest.raises(ValueError): cache_identity(dict(m,input_fields=['rgb','native_success']))
    with pytest.raises(ValueError): cache_identity(dict(m,feature_stage='transformer_0'))


def test_probes_are_fit_only_and_report_clustered_audit_not_policy_success():
    s, a = synthetic_cache()
    result = evaluate_features(a['features'], a['targets'], a['valid'], a['episode_ids'], s)
    assert result['readouts']['ridge']['audit_mean'] < .02
    assert not result['improved_task_success_established']
    assert not result['universal_unlearnability_established']
    # Audit labels cannot change selected ridge regularization or development score.
    changed = a['targets'].copy(); changed[np.isin(a['episode_ids'], s['partitions']['audit'])] += 100
    other = evaluate_features(a['features'], changed, a['valid'], a['episode_ids'], s)
    for key in ('selected_strength','development_episode_mse'):
        assert other['readouts']['ridge'][key] == result['readouts']['ridge'][key]


def test_nonlinear_probe_learns_nonlinearity_and_constant_geometry_stays_finite():
    x = np.linspace(-2,2,80)[:,None]; y = x*x
    model = fit_mlp(x,y,np.ones(y.shape,bool), epochs=300)
    assert np.mean((predict(model,x)-y)**2) < .05
    summary = representation_summary(np.ones((10,4)))
    assert summary['effective_rank'] == summary['participation_rank'] == 0


def test_probe_cache_rejects_duplicate_rows_stale_split_and_nonfinite_labels():
    s, a = synthetic_cache(); m = dict(version='lewam-feature-cache-v2', evidence_kind='synthetic', features=dict(features=metadata(s)))
    validate_cache(m,a,s)
    bad = deepcopy(a); bad['steps'][1] = bad['steps'][0]
    with pytest.raises(ValueError): validate_cache(m,bad,s)
    bad = deepcopy(m); bad['features']['features']['history_len'] = 4
    with pytest.raises(ValueError): validate_cache(bad,a,s)
    bad = deepcopy(a); bad['targets'][0,0] = np.nan
    with pytest.raises(ValueError): validate_cache(m,bad,s)
    bad['valid'][0,0] = False
    validate_cache(m,bad,s)


def test_end_to_end_cache_reader_requires_file_hashes_and_labels_synthetic(tmp_path):
    s,a = synthetic_cache(); np.savez(tmp_path/'features.npz', **a)
    (tmp_path/'split.json').write_text(json.dumps(s))
    m = dict(version='lewam-feature-cache-v2', evidence_kind='synthetic', features=dict(features=metadata(s)),
             arrays='features.npz', arrays_sha256=file_sha256(tmp_path/'features.npz'),
             split='split.json', split_file_sha256=file_sha256(tmp_path/'split.json'))
    (tmp_path/'manifest.json').write_text(json.dumps(m))
    result = probe(tmp_path/'manifest.json')
    assert result['evidence_kind'] == 'synthetic'
    assert result['new_policy_fits'] == 0
    (tmp_path/'split.json').write_text('{}')
    with pytest.raises(ValueError): probe(tmp_path/'manifest.json')


def test_cost_estimate_keeps_unknown_costs_unknown_and_never_authorizes():
    scope = dict(preflight=1, fit=2, contingency_fraction=.25)
    assert cost_estimate({},scope)['estimated_total_usd'] is None
    timing = dict(seconds_per_unit=3600, usd_per_hour=2, measurement_source='fixture', price_checked_at='2026-10-27')
    result = cost_estimate(dict(preflight=timing, fit=timing, storage_startup_egress_usd=1),scope)
    assert result['estimated_total_usd'] == 8.75
    assert not result['paid_execution_authorized'] and not result['invoice']
    with pytest.raises(ValueError): cost_estimate(dict(fit=dict(timing,seconds_per_unit=float('nan'))),dict(fit=1))


def test_shortlist_rejects_confirmation_and_keeps_at_most_two_per_family():
    row = dict(id='a',family='encoder',partition='development', ordinary_success=.6, rich_success=.7,
               integrity_passed=True,stage_regression_check_passed=True,estimated_replication_usd=10)
    result = screen_candidates([row,dict(row,id='b',rich_success=.72),dict(row,id='c',rich_success=.65),dict(row,id='d',integrity_passed=False)])
    assert [r['id'] for r in result['encoder']] == ['b','a']
    with pytest.raises(ValueError): screen_candidates([dict(row,partition='confirmation')])
    with pytest.raises(ValueError): screen_candidates([row,row])


def test_paper_changes_and_receipt_overwrites_fail_closed(tmp_path):
    (tmp_path/'paper.pdf').write_bytes(b'pdf')
    frozen = dict(sources={'paper.pdf':file_sha256(tmp_path/'paper.pdf')},candidate_commit='x',pdf_sha256='x')
    verify_frozen_paper(tmp_path,frozen)
    (tmp_path/'paper.pdf').write_bytes(b'changed')
    with pytest.raises(ValueError): verify_frozen_paper(tmp_path,frozen)
    write_new(tmp_path/'receipt.json',dict(status='failed'))
    with pytest.raises(ValueError): write_new(tmp_path/'receipt.json',dict(status='passed'))


def test_classification_probes_calibrate_on_development_and_score_audit_separately():
    s, a = synthetic_cache()
    x = a['features']
    labels = (x[:, 0]+.2*x[:, 1] > 0).astype(float)[:, None]
    result = evaluate_classification(x, labels, np.ones(labels.shape, bool), a['episode_ids'], s)
    assert result['readouts']['linear']['audit']['accuracy'] > .95
    assert result['readouts']['linear']['audit']['macro_f1'] > .95
    assert result['readouts']['linear']['audit']['log_loss'] < result['readouts']['linear']['fit_prior_baseline_audit']['log_loss']
    changed = labels.copy()
    changed[np.isin(a['episode_ids'], s['partitions']['audit'])] = 1-changed[np.isin(a['episode_ids'], s['partitions']['audit'])]
    other = evaluate_classification(x, changed, np.ones(labels.shape, bool), a['episode_ids'], s)
    for key in ('selected_weight_decay', 'temperature', 'development_episode_log_loss'):
        assert other['readouts']['linear'][key] == result['readouts']['linear'][key]


def test_classification_metrics_include_probability_quality_and_class_support():
    metrics = classification_metrics(np.asarray([0, 1, 1]), np.asarray([[.9, .1], [.2, .8], [.6, .4]]))
    assert metrics['accuracy'] == pytest.approx(2/3)
    assert metrics['support'] == {'0': 1, '1': 2}
    assert metrics['log_loss'] > 0 and metrics['brier'] > 0
    with pytest.raises(ValueError): classification_metrics(np.asarray([0]), np.asarray([[2., -1.]]))
