"""Unlaunched, CPU-only matched action-learning smoke; no rollout/checkpoint.

Run only in the project's native runtime after a separately approved compute cap.
This action-only diagnostic is not the native joint training objective.
"""
from pathlib import Path
import argparse
import json
import sys
import time

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import numpy as np
from lewam.rich_supervision.provenance import atomic_json, file_sha256, utc_now
from lewam.rich_supervision.state_learning import (
    ARMS, UPDATES, batch_indices, action_window, select_adaptation_groups,
    window_starts, summarize_learning,
)
from lewam.rich_supervision.transforms import stable_seed


def collect(storage, selection):
    import h5py
    from check_state_information import scene_observation
    from lewam.rich_supervision.state_information import CausalStateHistory, TrainStateStatistics
    from lewam.rich_supervision.square_runtime import SquareRuntime
    from lewam.rich_supervision.square import prepared_root, DATASET_SHA256, array_hash

    prepared = prepared_root(storage)
    source = storage / 'datasets/square/ph/demo_v15.hdf5'
    assert file_sha256(source) == DATASET_SHA256
    split = json.loads((prepared / 'split.json').read_text())
    assert selection == select_adaptation_groups(split), 'Frozen selection must match saved data'
    inventory = {r['episode_id']: r for r in split['episodes']}
    pixels = np.load(prepared / 'pixels.npy', mmap_mode='r')
    geometry = np.load(prepared / 'geometry.npy', mmap_mode='r')
    batches = {role: [] for role in ('fit', 'holdout')}
    chosen = set(selection['fit_episodes'] + selection['holdout_episodes'])
    identities = {}
    with (prepared / 'label_identities.jsonl').open() as stream:
        for line in stream:
            identity = json.loads(line)
            if identity['episode_id'] in chosen:
                key = (identity['episode_id'], identity['step'])
                assert key not in identities, 'Duplicate frame identity'
                identities[key] = identity
    with h5py.File(source, 'r') as h:
        runtime = SquareRuntime(json.loads(h['data'].attrs['env_args']))
        try:
            for role in batches:
                for episode in selection[role + '_episodes']:
                    group = h['data'][episode]
                    raw = np.asarray(group['actions'], dtype=np.float32)
                    assert len(raw) == inventory[episode]['length'] == len(group['states'])
                    starts = set(map(int, window_starts(len(raw))))
                    offset = inventory[episode]['offset']
                    runtime.reset(group.attrs['model_file'], group['states'][0])
                    history = CausalStateHistory()
                    history.reset(episode)
                    # Restore the same way as original image preparation. No actions executed.
                    for step in range(max(starts) + 1):
                        runtime.restore(group['states'][step])
                        features, pad = history.observe(episode, step, scene_observation(runtime.env.env))
                        if step in starts:
                            assert not pad.any()
                            assert np.array_equal(runtime.geometry(), geometry[offset + step]), 'Cached geometry alignment failed'
                            for frame in (step - 1, step):
                                identity = identities[(episode, frame)]
                                row = offset + frame
                                assert identity['row'] == row
                                assert array_hash(np.asarray(group['states'][frame])) == identity['state_sha256']
                                assert array_hash(np.asarray(pixels[row]).transpose(1, 2, 0)) == identity['rgb_sha256']
                                assert array_hash(np.asarray(geometry[row])) == identity['target_sha256']
                            target, valid = action_window(raw, step)
                            image = np.asarray(pixels[offset + step - 1:offset + step + 1, :, 11:213, 11:213]).copy()
                            batches[role].append(dict(episode=episode, step=step, features=features,
                                images=image, pad=pad, target=target, valid=valid,
                                raw_state_sha256=array_hash(np.asarray(group['states'][step])),
                                image_sha256=array_hash(image), features_sha256=array_hash(features)))
                        history.record_action(raw[step])
        finally:
            runtime.close()
    # Each selected history contributes two rows. No adaptation-holdout normalization.
    stats = TrainStateStatistics.fit(np.concatenate([r['features'] for r in batches['fit']]),
        [r['episode'] for r in batches['fit'] for _ in range(2)], set(selection['fit_episodes']))
    return batches, stats


def main():
    import torch
    from lewam.models.lewam import build_model
    from lewam.train.utils import _IMG_MEAN, _IMG_STD
    from lewam.rich_supervision.square_corrections import SOURCE_SHA, CONFIG_SHA, source_root
    from lewam.rich_supervision.state_conditioning import StateConditioner
    from lewam.rich_supervision.reproducibility import state_hash

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--storage', type=Path, required=True)
    p.add_argument('--selection', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    a = p.parse_args()
    # Durable single-use marker is created before any model/data work. No retries.
    a.output.mkdir(parents=True, exist_ok=False)
    atomic_json(a.output / 'started.json', dict(created_at=utc_now(), script_sha256=file_sha256(Path(__file__)),
        status='started', paid_execution_authorized_by_script=False))
    tick = time.monotonic()
    torch.set_num_threads(8)
    torch.set_num_interop_threads(4)
    torch.use_deterministic_algorithms(True)
    torch.manual_seed(7)
    checkpoint = source_root(a.storage)
    weights, config_path = checkpoint / 'lewam_best.pt', checkpoint / 'lewam_config.json'
    assert file_sha256(weights) == SOURCE_SHA and file_sha256(config_path) == CONFIG_SHA
    cfg = json.loads(config_path.read_text())
    assert cfg['history_len'] == 2 and cfg['history_stride'] == 1 and cfg['goal_type'] == 'none'
    base = build_model(cfg).cpu().eval()
    original = torch.load(weights, map_location='cpu', weights_only=True)
    base.load_state_dict(original, strict=True)
    assert base.num_views == 1
    assert base.action_head == 'flow' and base.num_actions_pred == 10 and base.action_raw_dim == 7
    for parameter in base.parameters():
        parameter.requires_grad_(False)
    initial = state_hash(base.state_dict())
    selection = json.loads(a.selection.read_text())
    batches, stats = collect(a.storage, selection)
    data = {}
    for role, rows in batches.items():
        image = torch.from_numpy(np.stack([r['images'] for r in rows])).float().reshape(-1, 3, 202, 202)
        with torch.no_grad():
            visual = base.encode((image / 255 - _IMG_MEAN) / _IMG_STD).reshape(len(rows), 2, base.z_dim)
        target = torch.from_numpy(np.stack([r['target'] for r in rows]))
        target = (target - torch.tensor(cfg['action_mean'])) / torch.tensor(cfg['action_std'])
        data[role] = dict(visual=visual, target=target,
            state=torch.from_numpy(stats.transform(np.stack([r['features'] for r in rows]))),
            pad=torch.from_numpy(np.stack([r['pad'] for r in rows])),
            valid=torch.from_numpy(np.stack([r['valid'] for r in rows])))
    atomic_json(a.output / 'data.json', dict(selection=selection,
        statistics=dict(mean=stats.mean.tolist(), std=stats.std.tolist(), rows=stats.rows, episodes=stats.episodes),
        identities={role: [{k: r[k] for k in ('episode', 'step', 'raw_state_sha256', 'image_sha256', 'features_sha256')} for r in rows]
                    for role, rows in batches.items()}, source_sha256=SOURCE_SHA, config_sha256=CONFIG_SHA))

    def objective(adapter, batch, real_state, seed):
        # Match native action-flow time distribution; independent fixed evaluation draws.
        generator = torch.Generator().manual_seed(seed)
        target = batch['target']
        tau = torch.rand(len(target), generator=generator) ** (1. / base.flow_alpha_act)
        noise = torch.randn(target.shape, generator=generator)
        noisy = torch.lerp(noise, target, tau[:, None, None])
        state = batch['state'] if real_state else torch.zeros_like(batch['state'])
        conditioned = adapter(batch['visual'], state, batch['pad'])
        clean = target.new_zeros(len(target), base.n_clean_actions, base.action_raw_dim)
        future = target.new_zeros(len(target), base.n_state_tokens, base.z_dim)
        pred, _ = base.forward_mot(conditioned, batch['pad'], clean, noisy, future,
            tau, torch.ones_like(tau))
        return base._masked_mse(pred, target - noise, batch['valid'])

    def evaluate(adapter, real_state):
        with torch.no_grad():
            return {role: float(objective(adapter, batch, real_state,
                stable_seed(7, role, 'fixed-evaluation-noise'))) for role, batch in data.items()}

    results, records, trainable = {}, {}, None
    for arm in ARMS:
        base.load_state_dict(original, strict=True)
        for name, parameter in base.named_parameters():
            parameter.requires_grad_(name.startswith('action_out.'))
        torch.manual_seed(7)
        adapter = StateConditioner(base.z_dim).cpu().eval()
        names = ['base.' + name for name, parameter in base.named_parameters() if parameter.requires_grad]
        names += ['adapter.' + name for name, _ in adapter.named_parameters()]
        if trainable is None:
            trainable = names
        assert trainable == names
        parameters = [p for p in base.parameters() if p.requires_grad] + list(adapter.parameters())
        optimizer = torch.optim.AdamW(parameters, lr=1e-3, weight_decay=0)
        real_state = arm == 'image_state'
        adapter_initial = state_hash(adapter.state_dict())
        before = evaluate(adapter, real_state)
        coverage = np.zeros(len(batches['fit']), dtype=np.int64)
        curve = [dict(update=0, **before)]
        for step in range(UPDATES):
            indices = batch_indices(len(coverage), step)
            coverage[indices] += 1
            batch = {k: v[indices] for k, v in data['fit'].items()}
            optimizer.zero_grad(set_to_none=True)
            loss = objective(adapter, batch, real_state, stable_seed(7, step, 'training-noise'))
            loss.backward()
            norm = torch.nn.utils.clip_grad_norm_(parameters, 1., error_if_nonfinite=True)
            optimizer.step()
            assert np.isfinite([float(loss.detach()), float(norm)]).all()
            if (step + 1) % 16 == 0:
                curve.append(dict(update=step + 1, **evaluate(adapter, real_state)))
                atomic_json(a.output / (arm + '_progress.json'), dict(curve=curve, coverage=coverage.tolist()))
                print(json.dumps(dict(arm=arm, update=step + 1, losses=curve[-1])), flush=True)
        after = curve[-1]
        results[arm] = dict(train_before=before['fit'], train_after=after['fit'],
            adaptation_holdout_before=before['holdout'], adaptation_holdout_after=after['holdout'])
        # Hash every frozen parameter AND buffer, excluding only the trained output head.
        frozen = {k: v for k, v in base.state_dict().items() if not k.startswith('action_out.')}
        assert state_hash(frozen) == state_hash({k: v for k, v in original.items() if not k.startswith('action_out.')})
        records[arm] = dict(curve=curve, coverage=coverage.tolist(), adapter_initial_sha256=adapter_initial,
            adapter_final_sha256=state_hash(adapter.state_dict()), final_model_state_sha256=state_hash(base.state_dict()))
    assert records['image_only']['adapter_initial_sha256'] == records['image_state']['adapter_initial_sha256']
    assert records['image_only']['coverage'] == records['image_state']['coverage']
    assert results['image_only']['train_before'] == results['image_state']['train_before']
    assert results['image_only']['adaptation_holdout_before'] == results['image_state']['adaptation_holdout_before']
    atomic_json(a.output / 'summary.json', dict(**summarize_learning(results), losses=results, records=records,
        trainable_names=trainable, updates_per_arm=UPDATES, source_state_sha256=initial,
        source_sha256=SOURCE_SHA, config_sha256=CONFIG_SHA, selection_sha256=selection['sha256'],
        seconds=time.monotonic() - tick, objective='action-flow only; zero clean/future slots; no world/SIGReg loss',
        normalization='source action statistics; state statistics fit on tiny adaptation fit only',
        simulator_actions_executed=0, rollouts=0, deployable_checkpoints_saved=False,
        frozen_backbone_and_buffers_unchanged=True, completed_at=utc_now()))


if __name__ == '__main__':
    main()
