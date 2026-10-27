"""Reconstruct causal labels from saved states, then run frozen fit/development probes."""
from pathlib import Path
from collections import defaultdict
import argparse
import hashlib
import json
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from lewam.rich_supervision.corrected_labels import fit_development_rows, population_masks, require_identical_features
from lewam.rich_supervision.provenance import file_sha256, utc_now
from lewam.rich_supervision.research_cache import causal_target_labels
from lewam.rich_supervision.research_probes import (classification_metrics, episode_errors, fit_mlp, fit_ridge,
    fit_softmax, normalization, predict, predict_proba)
from scripts.rich.research_program import write_new

BASE = ROOT.parent/'artifacts/research_v2'
CACHE = BASE/'information_cache_output_v1'
EVIDENCE_ROOT = ROOT/'experiments/rich_supervision/research_v2/corrected_label_evidence'
FEATURES = ('trunk_mean', 'trunk_grid_2x2', 'keypoint_mean', 'keypoint_maps', 'preprojector', 'latent',
            'transformer_0', 'transformer_1', 'transformer_2', 'transformer_3', 'privileged_state')
POPULATIONS = ('pooled', 'ordinary', 'corrective_prefix', 'post_takeover')


def sha_array(value):
    return hashlib.sha256(np.ascontiguousarray(value)).hexdigest()


def load_inputs():
    geometry_manifest = json.loads((CACHE/'geometry_manifest.json').read_text())
    stage_manifest = json.loads((CACHE/'stage_manifest.json').read_text())
    for manifest in (geometry_manifest, stage_manifest):
        assert file_sha256(CACHE/manifest['arrays']) == manifest['arrays_sha256']
        assert file_sha256(CACHE/'split.json') == manifest['split_file_sha256']
    split = json.loads((CACHE/'split.json').read_text())
    with np.load(CACHE/geometry_manifest['arrays'], allow_pickle=False) as arrays:
        geometry = {key: arrays[key] for key in arrays.files}
    with np.load(CACHE/stage_manifest['arrays'], allow_pickle=False) as arrays:
        stage = {key: arrays[key] for key in arrays.files}
    for key in ('episode_ids', 'case_ids', 'steps', 'sources', 'partitions'):
        np.testing.assert_array_equal(geometry[key], stage[key])
    eligible = ~np.isin(geometry['episode_ids'], split['partitions']['audit'])
    geometry = {key: value[eligible] for key, value in geometry.items()}
    stage = {key: value[eligible] for key, value in stage.items()}
    require_identical_features(geometry, stage, FEATURES)
    keep = fit_development_rows(geometry['episode_ids'], split)
    data = {key: value[keep] for key, value in geometry.items()}
    old_stage = stage['targets'][keep, 0].astype(int)
    return data, old_stage, split, geometry_manifest, stage_manifest


def freeze_contract(output, evidence, data, split, geometry_manifest, stage_manifest):
    source_contract_path = BASE/'information_cache_contract_v1.json'
    source_contract = json.loads(source_contract_path.read_text())
    paths = [CACHE/geometry_manifest['arrays'], CACHE/stage_manifest['arrays'], CACHE/'split.json', source_contract_path,
             ROOT/'lewam/rich_supervision/research_cache.py', ROOT/'lewam/rich_supervision/corrected_labels.py',
             ROOT/'lewam/rich_supervision/research_probes.py', Path(__file__)]
    contract = dict(version='lewam-corrected-label-evidence-v1', created_at=utc_now(),
        execution='local saved-state restoration and readout fitting only', rows=len(data['steps']),
        fit_rows=int(np.sum(data['partitions'] == 'fit')), development_rows=int(np.sum(data['partitions'] == 'development')),
        episodes={name: len(set(data['episode_ids'][data['partitions'] == name])) for name in ('fit', 'development')},
        split_sha256=split['sha256'], inputs={str(path): file_sha256(path) for path in paths},
        feature_reference=str((CACHE/geometry_manifest['arrays']).resolve()),
        feature_arrays_sha256=geometry_manifest['arrays_sha256'], representations=list(FEATURES),
        target_timing='geometry/stage at t; geometry persistence at max(0,t-1)',
        populations=list(POPULATIONS), fitting='original pooled fit rows; no corrective-only variant',
        geometry_schedule=dict(ridge_alphas=[1., 10., 100.], mlp=dict(hidden=64, epochs=200, learning_rate=.01, seed=7),
            selection='development pooled episode-mean normalized MSE within each readout kind'),
        stage_schedule=dict(linear_weight_decays=[1e-4, 1e-3, 1e-2], mlp=dict(hidden=64, weight_decay=1e-3, epochs=200, learning_rate=.01, seed=7),
            temperatures=[.5, .75, 1., 1.5, 2., 3., 5.], selection='development pooled episode-mean log loss within each kind'),
        audit_rows_relabeled=0, audit_rows_scored=0, feature_extraction=0, simulator_actions=0, policy_updates=0, cloud_jobs=0)
    write_new(output/'contract.json', contract)
    write_new(evidence/'contract.json', contract)
    return source_contract


def reconstruct(output, evidence, data, old_stage, source_contract):
    import h5py
    from lewam.rich_supervision.square_runtime import SquareRuntime
    from lewam.rich_supervision.square_corrections import task_parts
    dataset = ROOT.parent/'artifacts/square/source/demo_v15.hdf5'
    assert file_sha256(dataset) == source_contract['dataset_sha256']
    grouped = defaultdict(list)
    for i, (source, case) in enumerate(zip(data['sources'], data['case_ids'])):
        grouped[(str(source), str(case))].append(i)
    fit_groups = [(key, rows) for key, rows in grouped.items() if data['partitions'][rows[0]] == 'fit']
    tiny = {'timestep_zero': None, 'stable': None, 'transition': None}
    tiny_checks = []
    labels = [None]*len(data['steps'])
    with h5py.File(dataset, 'r') as raw:
        runtime = SquareRuntime(json.loads(raw['data'].attrs['env_args']))
        try:
            def case_labels(source, case, rows, record_tiny=False):
                info = source_contract['corrections'].get(case)
                episode = str(data['episode_ids'][rows[0]])
                group = raw['data'][episode]
                trace = None
                if source == 'ordinary':
                    states = np.asarray(group['states'])
                    actions = np.asarray(group['actions'])
                    assert len(states) == len(actions)
                else:
                    path = BASE/'information_cache_inputs_v1'/f'{case}.npz'
                    assert file_sha256(path) == info['trace_sha256']
                    trace = np.load(path, allow_pickle=False)
                    states = np.concatenate([trace['states'], trace['post_states'][-1:]])
                runtime.reset(group.attrs['model_file'], states[0])
                _, _, nut_id, _, nut = task_parts(runtime.env.env)
                initial_height = float(runtime.env.env.sim.data.body_xpos[nut_id][2])
                def read_scene(step):
                    runtime.restore(states[step])
                    task = runtime.env.env
                    grasp = bool(task._check_grasp(task.robots[0].gripper, nut.contact_geoms))
                    raised = grasp and float(task.sim.data.body_xpos[nut_id][2])-initial_height >= .04
                    return runtime.geometry(), grasp, raised, bool(task._check_success())
                result = {}
                for i in rows:
                    step = int(data['steps'][i])
                    label = causal_target_labels(step, read_scene)
                    result[i] = label
                    if record_tiny:
                        kind = 'timestep_zero' if step == 0 else 'transition' if label['stage'] != (causal_target_labels(max(0, step-1), read_scene)['stage'] if step else label['stage']) else 'stable'
                        if tiny.get(kind) is None:
                            previous_stage = read_scene(max(0, step-1))[1:]
                            previous_stage_index = 3 if previous_stage[2] else 2 if previous_stage[1] else 1 if previous_stage[0] else 0
                            if kind != 'transition' or previous_stage_index != label['stage']:
                                check = dict(kind=kind, source=source, case_id=case, episode_id=episode, step=step,
                                    current_stage=int(label['stage']), previous_stage=int(previous_stage_index),
                                    current_state_sha256=sha_array(states[step]),
                                    previous_state_sha256=sha_array(states[max(0, step-1)]),
                                    geometry_previous_equals_current=bool(np.array_equal(label['geometry'], label['previous_geometry'])))
                                if source == 'corrective':
                                    check['input_image_sha256'] = sha_array(trace['pixels'][step])
                                    check['trace_state_matches'] = check['current_state_sha256'] == sha_array(trace['states'][step])
                                    assert check['trace_state_matches']
                                if kind == 'stable':
                                    runtime.restore(states[step]); first = runtime.image()
                                    runtime.restore(states[step]); second = runtime.image()
                                    assert np.array_equal(first, second)
                                    check['repeat_restore_image_sha256'] = sha_array(first)
                                    check['repeat_restore_pixel_equal'] = True
                                tiny[kind] = check
                                tiny_checks.append(check)
                if trace is not None:
                    trace.close()
                return result
            for (source, case), rows in fit_groups:
                if all(tiny.values()):
                    break
                case_labels(source, case, rows, record_tiny=True)
            assert all(tiny.values()), tiny
            assert tiny['timestep_zero']['geometry_previous_equals_current']
            assert tiny['stable']['current_stage'] == tiny['stable']['previous_stage']
            assert tiny['transition']['current_stage'] != tiny['transition']['previous_stage']
            write_new(output/'native_timing.json', dict(status='passed', checks=tiny_checks, simulator_actions=0))
            write_new(evidence/'native_timing.json', dict(status='passed', checks=tiny_checks, simulator_actions=0))
            for index, ((source, case), rows) in enumerate(grouped.items(), 1):
                result = case_labels(source, case, rows)
                for i, label in result.items():
                    labels[i] = label
                if index % 50 == 0:
                    print(f'labels {index}/{len(grouped)}', flush=True)
        finally:
            runtime.close()
    geometry = np.stack([row['geometry'] for row in labels]).astype(np.float32)
    previous = np.stack([row['previous_geometry'] for row in labels]).astype(np.float32)
    stage = np.asarray([row['stage'] for row in labels], dtype=np.int64)
    arrays = dict(episode_ids=data['episode_ids'], case_ids=data['case_ids'], steps=data['steps'], sources=data['sources'],
        partitions=data['partitions'], geometry=geometry, previous_geometry=previous, stage=stage,
        old_geometry=data['targets'], old_previous_geometry=data['previous_targets'], old_stage=old_stage)
    np.savez_compressed(output/'labels.npz', **arrays)
    populations = population_masks(data['sources'], data['case_ids'], data['steps'], source_contract['corrections'])
    reconciliation = {}
    for name, mask in populations.items():
        fit = mask & (data['partitions'] == 'fit'); dev = mask & (data['partitions'] == 'development')
        reconciliation[name] = dict(fit_rows=int(fit.sum()), development_rows=int(dev.sum()),
            stage_changed_fit=int(np.sum(stage[fit] != old_stage[fit])), stage_changed_development=int(np.sum(stage[dev] != old_stage[dev])),
            geometry_changed_fit=int(np.sum(np.any(geometry[fit] != data['targets'][fit], axis=1))),
            geometry_changed_development=int(np.sum(np.any(geometry[dev] != data['targets'][dev], axis=1))),
            old_persistence_direction_reversed=True,
            current_support={str(i): int(np.sum(stage[dev] == i)) for i in range(4)})
    write_new(output/'reconciliation.json', reconciliation)
    write_new(evidence/'reconciliation.json', reconciliation)
    print(json.dumps(reconciliation, indent=2))


def geometry_metrics(prediction, target, valid, episodes, scale):
    per_episode = episode_errors(prediction, target, valid, episodes, scale)
    return dict(episode_mse=float(np.mean(list(per_episode.values()))),
        row_mse=float(np.mean(((prediction-target)/scale)[valid]**2)),
        per_coordinate_raw_rmse=np.sqrt(np.mean((prediction-target)**2, axis=0)).tolist(), per_episode=per_episode)


def score(output, evidence, data, split, source_contract):
    with np.load(output/'labels.npz', allow_pickle=False) as arrays:
        labels = {key: arrays[key] for key in arrays.files}
    for key in ('episode_ids', 'case_ids', 'steps', 'sources', 'partitions'):
        np.testing.assert_array_equal(labels[key], data[key])
    fit = data['partitions'] == 'fit'; dev = data['partitions'] == 'development'
    masks = population_masks(data['sources'], data['case_ids'], data['steps'], source_contract['corrections'])
    geometry, previous, stage = labels['geometry'].astype(float), labels['previous_geometry'].astype(float), labels['stage']
    _, _, mean, scale = normalization(data['trunk_mean'][fit], geometry[fit], np.ones(geometry[fit].shape, bool))
    valid = np.ones(geometry.shape, bool)
    results = {'geometry': {}, 'stage': {}}
    predictions = {}
    selections = {'geometry': {}, 'stage': {}}
    for feature in FEATURES:
        x = data[feature].astype(float)
        candidates = [('ridge', alpha, fit_ridge(x[fit], geometry[fit], valid[fit], alpha)) for alpha in (1., 10., 100.)]
        candidates.append(('mlp', 64, fit_mlp(x[fit], geometry[fit], valid[fit])))
        feature_result = {}
        for kind in ('ridge', 'mlp'):
            eligible = [row for row in candidates if row[0] == kind]
            ranked = []
            for _, strength, model in eligible:
                errors = episode_errors(predict(model, x[dev]), geometry[dev], valid[dev], data['episode_ids'][dev], scale)
                ranked.append((float(np.mean(list(errors.values()))), strength, model))
            development_score, strength, model = min(ranked, key=lambda row: (row[0], row[1]))
            prediction = predict(model, x[dev])
            predictions[f'geometry__{feature}__{kind}'] = prediction
            subsets = {name: geometry_metrics(prediction[masks[name][dev]], geometry[dev][masks[name][dev]], valid[dev][masks[name][dev]],
                data['episode_ids'][dev][masks[name][dev]], scale) for name in POPULATIONS}
            baselines = {name: dict(
                fit_mean=geometry_metrics(np.broadcast_to(mean, geometry[dev][masks[name][dev]].shape), geometry[dev][masks[name][dev]],
                    valid[dev][masks[name][dev]], data['episode_ids'][dev][masks[name][dev]], scale),
                previous=geometry_metrics(previous[dev][masks[name][dev]], geometry[dev][masks[name][dev]], valid[dev][masks[name][dev]],
                    data['episode_ids'][dev][masks[name][dev]], scale)) for name in POPULATIONS}
            feature_result[kind] = dict(selected_strength=strength, development_score=development_score, subsets=subsets, baselines=baselines)
            selections['geometry'].setdefault(feature, {})[kind] = dict(strength=strength, development_score=development_score)
        results['geometry'][feature] = feature_result
        print(f'geometry {feature}', flush=True)
        labels_1d = stage.astype(np.int64)
        classes = 4
        candidates = [('linear', strength, fit_softmax(x[fit], labels_1d[fit], hidden=0, weight_decay=strength))
                      for strength in (1e-4, 1e-3, 1e-2)]
        candidates.append(('mlp', 1e-3, fit_softmax(x[fit], labels_1d[fit], hidden=64, weight_decay=1e-3)))
        feature_result = {}
        for kind in ('linear', 'mlp'):
            ranked = []
            for _, strength, model in [row for row in candidates if row[0] == kind]:
                losses = []
                for temperature in (.5, .75, 1., 1.5, 2., 3., 5.):
                    probability = predict_proba(model, x[dev], temperature)
                    per_episode = {str(e): classification_metrics(labels_1d[dev][data['episode_ids'][dev] == e],
                        probability[data['episode_ids'][dev] == e])['log_loss'] for e in sorted(set(data['episode_ids'][dev]))}
                    losses.append((float(np.mean(list(per_episode.values()))), temperature))
                development_score, temperature = min(losses, key=lambda row: (row[0], row[1]))
                ranked.append((development_score, strength, temperature, model))
            development_score, strength, temperature, model = min(ranked, key=lambda row: (row[0], row[1], row[2]))
            probability = predict_proba(model, x[dev], temperature)
            predictions[f'stage__{feature}__{kind}'] = probability
            subsets = {name: classification_metrics(labels_1d[dev][masks[name][dev]], probability[masks[name][dev]]) for name in POPULATIONS}
            prior = np.bincount(labels_1d[fit], minlength=classes)/fit.sum()
            baselines = {name: classification_metrics(labels_1d[dev][masks[name][dev]],
                np.broadcast_to(prior, probability[masks[name][dev]].shape)) for name in POPULATIONS}
            feature_result[kind] = dict(selected_weight_decay=strength, temperature=temperature,
                development_score=development_score, subsets=subsets, fit_prior_baseline=baselines)
            selections['stage'].setdefault(feature, {})[kind] = dict(strength=strength, temperature=temperature, development_score=development_score)
        results['stage'][feature] = feature_result
        print(f'stage {feature}', flush=True)
    np.savez_compressed(output/'predictions.npz', episode_ids=data['episode_ids'][dev], case_ids=data['case_ids'][dev],
        steps=data['steps'][dev], sources=data['sources'][dev], **predictions)
    write_new(output/'results.json', results)
    summary = dict(status='completed', created_at=utc_now(), rows=int(dev.sum()), selections=selections,
        results=results, audit_rows_scored=0, feature_extraction=0, simulator_actions=0, policy_updates=0, cloud_jobs=0,
        improved_task_success_established=False)
    write_new(evidence/'results.json', summary)
    print(json.dumps(selections, indent=2))


def main(output, stage):
    evidence = EVIDENCE_ROOT/output.name
    output.mkdir(parents=True, exist_ok=False)
    evidence.mkdir(parents=True, exist_ok=False)
    data, old_stage, split, geometry_manifest, stage_manifest = load_inputs()
    source_contract = freeze_contract(output, evidence, data, split, geometry_manifest, stage_manifest)
    if stage in ('labels', 'all'):
        reconstruct(output, evidence, data, old_stage, source_contract)
    if stage in ('score', 'all'):
        score(output, evidence, data, split, source_contract)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=['labels', 'score', 'all'])
    parser.add_argument('--output', type=Path, default=BASE/'corrected_label_evidence_v1')
    args = parser.parse_args()
    main(args.output, args.stage)
