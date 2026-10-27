"""Run the frozen post-takeover action-history robustness contract locally."""
from pathlib import Path
import argparse
import json
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from lewam.rich_supervision.action_history import delayed_actions, mean_row_errors, perturb_actions, residual_prediction
from lewam.rich_supervision.provenance import file_sha256, utc_now
from lewam.rich_supervision.research_probes import paired_interval, predict
from lewam.rich_supervision.splits import content_hash
from scripts.rich.research_program import write_new

BASE = ROOT.parent/'artifacts/research_v2'
SOURCE = BASE/'action_transition_v2'
CACHE = BASE/'information_cache_output_v1'
EVIDENCE_ROOT = ROOT/'experiments/rich_supervision/research_v2/action_history_robustness_evidence'
MODELS = ('persistence', 'history', 'matched', 'visual')
CONDITIONS = ('clean', 'missing', 'delayed_2', 'delayed_4', 'noise_0.10', 'noise_0.25', 'noise_0.50')


def load_readouts():
    with np.load(SOURCE/'readout_parameters.npz', allow_pickle=False) as arrays:
        models = {}
        for name in ('visual', 'matched', 'history'):
            models[name] = {key.removeprefix(name+'_'): arrays[key].astype(float)
                            for key in arrays.files if key.startswith(name+'_')}
        models['history']['kind'] = 'mlp'
        models['history']['params'] = [models['history'].pop(f'param_{i}') for i in range(4)]
        for name in ('visual', 'matched'):
            models[name]['kind'] = 'ridge'
    return models


def row_identities(episodes, cases, steps):
    return [f'{episode}|{case}|{int(step)}' for episode, case, step in zip(episodes, cases, steps)]


def grouped_results(errors, episodes, cases, groups):
    results = {}
    for name, mask in groups.items():
        episode_values = {}
        for episode in sorted(set(episodes[mask])):
            keep = mask & (episodes == episode)
            episode_values[str(episode)] = {model: float(np.mean(errors[model][keep])) for model in MODELS}
        if not episode_values:
            continue
        comparisons = {}
        for model in MODELS[:-1]:
            deltas = [row[model]-row['visual'] for row in episode_values.values()]
            comparisons[model+'_minus_visual'] = dict(
                mean=float(np.mean(deltas)), interval=paired_interval(deltas) if len(deltas) > 1 else None,
                episodes_visual_better=int(np.sum(np.asarray(deltas) > 0)))
        results[name] = dict(rows=int(mask.sum()), episodes=len(episode_values), cases=len(set(cases[mask])),
            mse={model: float(np.mean([row[model] for row in episode_values.values()])) for model in MODELS},
            comparisons=comparisons, episode_values=episode_values)
    return results


def main(output):
    output.mkdir(parents=True, exist_ok=False)
    evidence = EVIDENCE_ROOT/output.name
    evidence.mkdir(parents=True, exist_ok=False)
    started = utc_now()
    manifest = json.loads((ROOT/'experiments/rich_supervision/research_v2/action_transition_evidence/validation.json').read_text())
    expected = manifest['large_artifacts']
    inputs = {}
    for path in (SOURCE/'predictions.npz', SOURCE/'readout_parameters.npz'):
        assert file_sha256(path) == expected[str(path)]['sha256']
        inputs[str(path)] = file_sha256(path)
    cache_manifest = json.loads((CACHE/'corrective_action_manifest.json').read_text())
    cache_path = CACHE/cache_manifest['arrays']
    assert file_sha256(cache_path) == cache_manifest['arrays_sha256']
    inputs[str(cache_path)] = file_sha256(cache_path)
    contract_path = BASE/'information_cache_contract_v1.json'
    source_contract = json.loads(contract_path.read_text())
    split = json.loads((CACHE/'split.json').read_text())
    with np.load(SOURCE/'predictions.npz', allow_pickle=False) as saved:
        data = {key: saved[key] for key in saved.files}
    with np.load(cache_path, allow_pickle=False) as arrays:
        keep = np.isin(arrays['episode_ids'], split['partitions']['fit']+split['partitions']['development'])
        episodes, cases, steps = (arrays[key][keep] for key in ('episode_ids', 'case_ids', 'steps'))
        previous = arrays['previous_targets'][keep].astype(float)
        features = arrays['transformer_0'][keep].astype(float)
    fit = np.isin(episodes, split['partitions']['fit'])
    development = ~fit
    assert not np.isin(episodes, split['partitions']['audit']).any()
    identities = row_identities(episodes, cases, steps)
    saved_identities = row_identities(data['episode_ids'], data['case_ids'], data['steps'])
    index = {identity: i for i, identity in enumerate(identities)}
    dev_indices = np.asarray([index[identity] for identity in saved_identities])
    assert np.array_equal(previous[dev_indices], data['persistence'])
    assert len(set(saved_identities)) == len(data['steps']) == 444
    temporal = np.asarray(['prefix' if step < source_contract['corrections'][case]['takeover_step'] else 'post'
                           for case, step in zip(data['case_ids'], data['steps'])])
    post = temporal == 'post'
    assert post.sum() == 167
    fit_post = fit & np.asarray([step >= source_contract['corrections'][case]['takeover_step']
                                 for case, step in zip(cases, steps)])
    scales = previous[fit_post].std(axis=0)
    assert (scales > 0).all()
    contract = dict(version='lewam-action-history-robustness-v1', created_at=started,
        scope='167 post-takeover development rows from 24 episodes; clean prefix separately; no audit',
        primary_rows=int(post.sum()), primary_episodes=len(set(data['episode_ids'][post])),
        primary_identity_sha256=content_hash(sorted(np.asarray(saved_identities)[post].tolist())),
        inputs=inputs, models={name: {key: list(value.shape) if isinstance(value, np.ndarray) else value
            for key, value in model.items() if key != 'params'} for name, model in load_readouts().items()},
        conditions=list(CONDITIONS), noise_multipliers=[.10, .25, .50], seeds=list(range(10)),
        fit_previous_action_std=scales.tolist(), initial_history='zero raw action for negative delay indices',
        noise='independent standard normal per row/dimension/seed, clipped to +/-2 before scaling; actions clipped to [-1,1]',
        aggregation='average ten draws within rows, then equal-weight source episodes; shared episode bootstrap draws',
        residual='add supplied perturbed/delayed action', target_scale='original fit-derived absolute-action scale',
        no_refit=True, audit_rows_scored=0, feature_extraction=0, simulator_actions=0, policy_updates=0, cloud_jobs=0)
    write_new(output/'contract.json', contract)
    write_new(evidence/'contract.json', contract)
    models = load_readouts()
    clean = {'persistence': data['persistence'],
             'history': predict(models['history'], data['persistence']),
             'matched': residual_prediction(models['matched'], data['persistence']),
             'visual': residual_prediction(models['visual'], data['persistence'], features[dev_indices])}
    parity = {model: float(np.max(np.abs(clean[model]-data[model]))) for model in MODELS}
    assert max(parity.values()) < 1e-10, parity
    saved_errors = {model: mean_row_errors(clean[model], data['targets'], data['valid'], data['scale']) for model in MODELS}
    labels = json.loads((SOURCE/'labels.json').read_text())
    label_map = {(row['case_id'], row['step']): row for row in labels['rows']}
    physical = np.asarray(['transition' if label_map[(case, int(step))]['transition'] else 'stable'
                           for case, step in zip(data['case_ids'], data['steps'])])
    source = np.asarray(['shared_success' if source_contract['corrections'][case]['joint_success'] else 'progress_only'
                         for case in data['case_ids']])
    change = np.linalg.norm((data['targets']-data['persistence'])/data['scale'], axis=1)
    sharp = change > labels['fit_action_change_threshold']
    onset = np.asarray([step <= source_contract['corrections'][case]['takeover_step']+10
                        for case, step in zip(data['case_ids'], data['steps'])])
    groups = {'post_takeover': post, 'post/temporal/onset_0_10': post & onset,
              'post/temporal/continuation': post & ~onset, 'post/source/shared_success': post & (source == 'shared_success'),
              'post/source/progress_only': post & (source == 'progress_only'),
              'post/physical/transition': post & (physical == 'transition'), 'post/physical/stable': post & (physical == 'stable'),
              'post/action_change/sharp': post & sharp, 'post/action_change/smooth': post & ~sharp}
    clean_results = grouped_results(saved_errors, data['episode_ids'], data['case_ids'], groups)
    old = json.loads((SOURCE/'results.json').read_text())['groups']
    for name, result in clean_results.items():
        historical_name = name.replace('post/temporal/', 'temporal/')
        for model in MODELS:
            assert abs(result['mse'][model]-old[historical_name]['mse'][model]) < 1e-10
    conditions = {'clean': data['persistence'], 'missing': np.zeros_like(data['persistence'])}
    trace_actions = {}
    for case in sorted(set(data['case_ids'])):
        path = BASE/'information_cache_inputs_v1'/f'{case}.npz'
        assert file_sha256(path) == source_contract['corrections'][case]['trace_sha256']
        with np.load(path, allow_pickle=False) as trace:
            trace_actions[case] = np.concatenate([trace['actions'], np.zeros((1, 7))]).astype(float)
    for delay in (2, 4):
        values = np.zeros_like(data['persistence'])
        for case in sorted(set(data['case_ids'])):
            keep = data['case_ids'] == case
            values[keep] = delayed_actions(trace_actions[case], data['steps'][keep], delay)
        conditions[f'delayed_{delay}'] = values
    prediction_arrays = {}
    results = {}
    clipping = {}
    for condition in ('clean', 'missing', 'delayed_2', 'delayed_4'):
        history = conditions[condition]
        prediction_arrays[condition] = {'persistence': history, 'history': predict(models['history'], history),
            'matched': residual_prediction(models['matched'], history),
            'visual': residual_prediction(models['visual'], history, features[dev_indices])}
        errors = {model: mean_row_errors(value, data['targets'], data['valid'], data['scale'])
                  for model, value in prediction_arrays[condition].items()}
        results[condition] = grouped_results(errors, data['episode_ids'], data['case_ids'], groups)
    for multiplier in (.10, .25, .50):
        condition = f'noise_{multiplier:.2f}'
        draws = []
        clipping[condition] = []
        for seed in range(10):
            history, receipt = perturb_actions(data['persistence'], scales, seed, multiplier)
            draws.append(history)
            clipping[condition].append(receipt)
        histories = np.stack(draws)
        prediction_arrays[condition] = {
            'persistence': histories,
            'history': np.stack([predict(models['history'], history) for history in histories]),
            'matched': np.stack([residual_prediction(models['matched'], history) for history in histories]),
            'visual': np.stack([residual_prediction(models['visual'], history, features[dev_indices]) for history in histories])}
        errors = {model: mean_row_errors(value, data['targets'], data['valid'], data['scale'])
                  for model, value in prediction_arrays[condition].items()}
        results[condition] = grouped_results(errors, data['episode_ids'], data['case_ids'], groups)
    arrays = dict(episode_ids=data['episode_ids'], case_ids=data['case_ids'], steps=data['steps'],
                  post_takeover=post, targets=data['targets'], valid=data['valid'], scale=data['scale'],
                  fit_post_takeover_action_std=scales)
    for condition, values in prediction_arrays.items():
        for model, prediction in values.items():
            arrays[f'{condition}__{model}'] = prediction
    np.savez_compressed(output/'predictions.npz', **arrays)
    detailed = dict(results=results, clipping=clipping, clean_parity=parity,
                    clean_prefix_mse=grouped_results(saved_errors, data['episode_ids'], data['case_ids'], {'prefix': ~post})['prefix']['mse'])
    write_new(output/'results.json', detailed)
    summary = dict(status='completed', created_at=utc_now(), primary_rows=167, primary_episodes=24,
        conditions={condition: results[condition]['post_takeover']['mse'] for condition in CONDITIONS},
        comparisons={condition: results[condition]['post_takeover']['comparisons'] for condition in CONDITIONS},
        clean_parity=parity, clipping=clipping, audit_rows_scored=0, feature_extraction=0,
        simulator_actions=0, policy_updates=0, cloud_jobs=0, improved_task_success_established=False)
    write_new(evidence/'results.json', summary)
    np.savez_compressed(output/'subgroup_errors.npz', **{f'{condition}__{model}': mean_row_errors(
        prediction_arrays[condition][model], data['targets'], data['valid'], data['scale'])
        for condition in CONDITIONS for model in MODELS})
    print(json.dumps(summary, indent=2))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=BASE/'action_history_robustness_v1')
    main(parser.parse_args().output)
