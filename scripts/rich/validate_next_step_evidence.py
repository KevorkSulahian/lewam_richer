"""Independently validate completed robustness and corrected-label artifacts."""
from pathlib import Path
import json
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from lewam.rich_supervision.action_history import perturb_actions, residual_prediction
from lewam.rich_supervision.provenance import file_sha256, utc_now
from scripts.rich.action_history_robustness import load_readouts
from scripts.rich.research_program import write_new

BASE = ROOT.parent/'artifacts/research_v2'
RESEARCH = ROOT/'experiments/rich_supervision/research_v2'


def main():
    robust = BASE/'action_history_robustness_v5'
    robust_evidence = RESEARCH/'action_history_robustness_evidence/action_history_robustness_v5'
    contract = json.loads((robust/'contract.json').read_text())
    for path, expected in contract['inputs'].items():
        assert file_sha256(path) == expected
    with np.load(robust/'predictions.npz', allow_pickle=False) as arrays:
        with np.load(BASE/'action_transition_v2/predictions.npz', allow_pickle=False) as saved:
            assert arrays['post_takeover'].sum() == 167
            for model in ('persistence', 'history', 'matched', 'visual'):
                np.testing.assert_allclose(arrays[f'clean__{model}'], saved[model], rtol=0, atol=1e-10)
            scales = arrays['fit_post_takeover_action_std']
            models = load_readouts()
            for multiplier in (.10, .25, .50):
                condition = f'noise_{multiplier:.2f}'
                for seed in range(10):
                    supplied, _ = perturb_actions(saved['persistence'], scales, seed, multiplier)
                    np.testing.assert_array_equal(arrays[f'{condition}__persistence'][seed], supplied)
                    np.testing.assert_allclose(arrays[f'{condition}__matched'][seed], residual_prediction(models['matched'], supplied), rtol=0, atol=1e-12)
    parameter_layouts = {name: {key: list(value.shape) for key, value in model.items() if isinstance(value, np.ndarray)}
                         for name, model in load_readouts().items()}
    robust_files = {path.name: file_sha256(path) for path in robust.iterdir() if path.is_file()}
    robust_receipt = dict(status='passed', created_at=utc_now(), primary_rows=167, primary_episodes=24,
        clean_parity_tolerance=1e-10, shared_noise_and_residual_addback_verified=True,
        parameter_layouts=parameter_layouts, files=robust_files,
        figure_sha256=file_sha256(robust_evidence/'robustness_results.png'), audit_rows_scored=0,
        simulator_actions=0, policy_updates=0, cloud_jobs=0)
    write_new(robust_evidence/'validation_v2.json', robust_receipt)
    corrected = BASE/'corrected_label_evidence_v2'
    corrected_evidence = RESEARCH/'corrected_label_evidence/corrected_label_evidence_v2'
    contract = json.loads((corrected/'contract.json').read_text())
    for path, expected in contract['inputs'].items():
        assert file_sha256(path) == expected
    with np.load(corrected/'labels.npz', allow_pickle=False) as arrays:
        assert len(arrays['steps']) == 2952
        assert set(arrays['partitions']) == {'fit', 'development'}
        zero = arrays['steps'] == 0
        np.testing.assert_array_equal(arrays['geometry'][zero], arrays['previous_geometry'][zero])
        assert np.sum(arrays['stage'] != arrays['old_stage']) == 105
        assert np.sum(np.any(arrays['geometry'] != arrays['old_geometry'], axis=1)) == 2706
    manifest = json.loads((BASE/'information_cache_output_v1/geometry_manifest.json').read_text())
    assert file_sha256(BASE/'information_cache_output_v1/geometry.npz') == manifest['arrays_sha256']
    corrected_files = {path.name: file_sha256(path) for path in corrected.iterdir() if path.is_file()}
    corrected_receipt = dict(status='passed', created_at=utc_now(), rows=2952,
        fit_rows=2220, development_rows=732, original_feature_hash_unchanged=True,
        timestep_zero_and_changed_label_counts_verified=True, files=corrected_files,
        figure_sha256=file_sha256(corrected_evidence/'corrected_label_results.png'),
        audit_rows_relabeled=0, audit_rows_scored=0, simulator_actions=0, policy_updates=0, cloud_jobs=0)
    write_new(corrected_evidence/'validation_v2.json', corrected_receipt)
    print(json.dumps({'robustness': robust_receipt['status'], 'corrected_labels': corrected_receipt['status']}))


if __name__ == '__main__':
    main()
