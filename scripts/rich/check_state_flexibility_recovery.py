"""Versioned missing-pair recovery using immutable prior input/results.

No rollouts or model promotion; recovery snapshots stay outside Git. A fixed final-block control separates unfreezing from
state input on the same larger data; the original completed smoke is unchanged.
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
from lewam.rich_supervision.transforms import stable_seed
from lewam.rich_supervision.state_learning import action_window
from lewam.rich_supervision.state_flexibility import (
    RUN_ID, CONDITIONS, PASSES, BATCH_SIZE, EVALUATION_DRAWS,
    select_groups, window_starts, epoch_batches, parameter_allowed, contrasts,
)


from lewam.rich_supervision.state_flexibility_recovery import RUN_ID, MISSING, REUSED, initial_parity


def main():
    import torch
    from lewam.models.lewam import build_model
    from lewam.train.utils import _IMG_MEAN, _IMG_STD
    from lewam.rich_supervision.square_corrections import SOURCE_SHA, CONFIG_SHA, source_root
    from lewam.rich_supervision.state_conditioning import StateConditioner
    from lewam.rich_supervision.reproducibility import state_hash, atomic_torch_save
    from lewam.rich_supervision.square import array_hash

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--storage', type=Path, required=True)
    parser.add_argument('--selection', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--prior-manifest', type=Path, required=True)
    a = parser.parse_args()
    a.output.mkdir(parents=True, exist_ok=False)
    atomic_json(a.output / 'started.json', dict(status='started', created_at=utc_now(),
        script_sha256=file_sha256(Path(__file__)), run_id=RUN_ID))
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
    assert base.num_views == 1 and base.action_head == 'flow' and base.num_actions_pred == 10
    assert len(base.blocks) == cfg['depth'] == 4 and base.action_raw_dim == 7
    for p in base.parameters():
        p.requires_grad_(False)
    initial = state_hash(base.state_dict())
    selection = json.loads(a.selection.read_text())
    manifest = json.loads(a.prior_manifest.read_text())
    prior = a.storage / 'results/rich_supervision/modal' / manifest['prior_run_id']
    for relative, expected in manifest['files'].items():
        assert file_sha256(prior / relative) == expected, ('Prior artifact changed', relative)
    metadata = json.loads((prior / 'flexibility/data.json').read_text())
    assert metadata['selection'] == selection
    assert metadata['source_sha256'] == SOURCE_SHA and metadata['config_sha256'] == CONFIG_SHA
    identities = metadata['identities']
    probe = np.asarray(metadata['fixed_fit_probe_rows'], dtype=np.int64)
    assert np.array_equal(probe, np.sort(np.random.default_rng(stable_seed(7, 'fixed-fit-probe')).choice(960, 128, replace=False)))
    assert len(identities['fit']) == 960 and len(identities['holdout']) == 240
    data = {}
    with np.load(prior / 'flexibility/inputs.npz', allow_pickle=False) as cache:
        assert set(cache.files) == set(metadata['cached_arrays'])
        for name, record in metadata['cached_arrays'].items():
            assert list(cache[name].shape) == record['shape'] and array_hash(cache[name]) == record['sha256']
        for role in ('fit', 'holdout'):
            data[role] = {key: torch.from_numpy(np.ascontiguousarray(cache[role+'_'+key]))
                          for key in ('visual','target','state','pad','valid')}
    # Copy only small metadata/results; input arrays and recovery weights remain at prior paths.
    (a.output / 'data.json').write_bytes((prior / 'flexibility/data.json').read_bytes())
    results, names_by_condition, curve_initial = {}, {}, None
    reused_recovery = a.output / 'recovery'
    reused_recovery.mkdir()
    for condition in REUSED:
        record = json.loads((prior / f'flexibility/{condition}_result.json').read_text())
        assert record['updates'] == 600 and record['coverage'] == [10]*960
        saved = torch.load(prior / f'flexibility/recovery/{condition}.pt', map_location='cpu', weights_only=False)
        assert saved['completed_passes'] == 10 and saved['updates'] == 600
        assert saved['source_sha256'] == SOURCE_SHA and saved['source_state_sha256'] == initial
        assert saved['selection_sha256'] == selection['sha256'] and saved['data_sha256'] == file_sha256(prior/'flexibility/data.json')
        assert saved['adapter_initial_sha256'] == record['initial_adapter_sha256']
        results[condition] = record
        names_by_condition[condition] = list(saved['trainable_native'])
        if curve_initial is None:
            curve_initial = saved['before']
        else:
            assert all(np.array_equal(curve_initial[k], saved['before'][k]) for k in curve_initial)
        (a.output / f'{condition}_result.json').write_bytes((prior / f'flexibility/{condition}_result.json').read_bytes())
        (reused_recovery / f'{condition}.json').write_bytes((prior / f'flexibility/recovery/{condition}.json').read_bytes())
    atomic_json(a.output / 'reuse.json', dict(prior_run_id=manifest['prior_run_id'],
        prior_manifest_sha256=file_sha256(a.prior_manifest), prior_artifacts=manifest['files'],
        cached_inputs_path=str(prior/'flexibility/inputs.npz'), reused_conditions=list(REUSED),
        simulator_extraction_repeated=False, completed_fits_retrained=False))

    def per_window_loss(adapter, batch, real_state, tau, noise):
        target = batch['target']
        state = batch['state'] if real_state else torch.zeros_like(batch['state'])
        conditioned = adapter(batch['visual'], state, batch['pad'])
        noisy = torch.lerp(noise, target, tau[:, None, None])
        clean = target.new_zeros(len(target), base.n_clean_actions, base.action_raw_dim)
        future = target.new_zeros(len(target), base.n_state_tokens, base.z_dim)
        pred, _ = base.forward_mot(conditioned, batch['pad'], clean, noisy, future, tau, torch.ones_like(tau))
        per_token = (pred-(target-noise)).square().mean(-1) * batch['valid']
        return per_token.sum(-1) / batch['valid'].sum(-1).clamp(min=1)

    evaluation_inputs = {}
    for role, batch in data.items():
        indices = probe if role == 'fit' else np.arange(len(batch['target']))
        subset = {k: v[indices] for k, v in batch.items()}
        draws = []
        for draw in range(EVALUATION_DRAWS):
            generator = torch.Generator().manual_seed(stable_seed(7, role, draw, 'evaluation-flow'))
            tau = torch.rand(len(indices), generator=generator) ** (1. / base.flow_alpha_act)
            noise = torch.randn(subset['target'].shape, generator=generator)
            draws.append((tau, noise))
        evaluation_inputs[role] = (subset, draws)

    def evaluate(adapter, real_state):
        measured = {}
        with torch.no_grad():
            for role, (batch, draws) in evaluation_inputs.items():
                losses = []
                for tau, noise in draws:
                    chunks = []
                    for start in range(0, len(tau), BATCH_SIZE):
                        stop = start+BATCH_SIZE
                        selected = {k: v[start:stop] for k, v in batch.items()}
                        chunks.append(per_window_loss(adapter, selected, real_state, tau[start:stop], noise[start:stop]))
                    losses.append(torch.cat(chunks).numpy())
                measured[role] = np.stack(losses)
        return measured

    # Diagnose freeze-flag-associated rounding before ANY optimizer update.
    torch.manual_seed(7)
    diagnostic_adapter = StateConditioner(base.z_dim).cpu().eval()
    assert state_hash(diagnostic_adapter.state_dict()) == results[REUSED[0]]['initial_adapter_sha256']
    frozen_modes = []
    for mode in (False, True, False):
        for name, parameter in base.named_parameters():
            parameter.requires_grad_(parameter_allowed(name, len(base.blocks), mode))
        frozen_modes.append(evaluate(diagnostic_adapter, False))
        assert state_hash(base.state_dict()) == initial
    parity = dict(prior_to_current_frozen=initial_parity(curve_initial, frozen_modes[0]),
        frozen_to_trainable=initial_parity(frozen_modes[0], frozen_modes[1]),
        repeated_frozen=initial_parity(frozen_modes[0], frozen_modes[2]),
        exact_source_state_sha256=initial, optimizer_updates_during_diagnostic=0)
    atomic_json(a.output / 'numerical_parity.json', parity)
    assert all(parity[key]['passed'] for key in ('prior_to_current_frozen','frozen_to_trainable','repeated_frozen')), 'Initial numerical equivalence failed; no training permitted'
    del diagnostic_adapter
    holdout_episodes = sorted(selection['holdout_episodes'])
    for condition in MISSING:
        unfreeze = condition.startswith('block_')
        real_state = condition.endswith('_image_state')
        base.load_state_dict(original, strict=True)
        assert state_hash(base.state_dict()) == initial
        for name, p in base.named_parameters():
            p.requires_grad_(parameter_allowed(name, len(base.blocks), unfreeze))
            p.grad = None
        torch.manual_seed(7)
        adapter = StateConditioner(base.z_dim).cpu().eval()
        adapter_initial = state_hash(adapter.state_dict())
        head = list(base.action_out.parameters()) + list(adapter.parameters())
        groups = [dict(params=head, lr=1e-4)]
        if unfreeze:
            groups.append(dict(params=list(base.blocks[-1].parameters()), lr=1e-5))
        optimizer = torch.optim.AdamW(groups, weight_decay=1e-4)
        parameters = [p for group in groups for p in group['params']]
        assert len({id(p) for p in parameters}) == len(parameters)
        assert {id(p) for p in parameters} == {id(p) for p in base.parameters() if p.requires_grad} | {id(p) for p in adapter.parameters()}
        names = [name for name, p in base.named_parameters() if p.requires_grad]
        names_by_condition[condition] = names
        before = evaluate(adapter, real_state)
        if curve_initial is None:
            curve_initial = before
        comparison = initial_parity(curve_initial, before)
        atomic_json(a.output / (condition+'_initial_parity.json'), comparison)
        assert comparison['passed'], 'Initial numerical equivalence failed before this fit'
        curve = [dict(pass_number=0, updates=0, fit_probe=float(before['fit'].mean()), holdout=float(before['holdout'].mean()))]
        coverage = np.zeros(960, np.int64)
        updates, first_block_gradient = 0, None
        order_hashes = []
        for epoch in range(PASSES):
            batches_for_epoch = epoch_batches(960, epoch)
            order_hashes.append(array_hash(np.concatenate(batches_for_epoch)))
            training_sum = 0.
            for step, indices in enumerate(batches_for_epoch):
                batch = {k: v[indices] for k, v in data['fit'].items()}
                generator = torch.Generator().manual_seed(stable_seed(7, epoch, step, 'training-flow'))
                tau = torch.rand(len(indices), generator=generator) ** (1. / base.flow_alpha_act)
                noise = torch.randn(batch['target'].shape, generator=generator)
                optimizer.zero_grad(set_to_none=True)
                loss = per_window_loss(adapter, batch, real_state, tau, noise).mean()
                loss.backward()
                if unfreeze and first_block_gradient is None:
                    first_block_gradient = float(torch.sqrt(sum(p.grad.square().sum() for p in base.blocks[-1].parameters() if p.grad is not None)))
                    assert np.isfinite(first_block_gradient) and first_block_gradient > 1e-10
                assert all(p.grad is None for name, p in base.named_parameters() if not parameter_allowed(name, len(base.blocks), unfreeze))
                norm = torch.nn.utils.clip_grad_norm_(parameters, 1., error_if_nonfinite=True)
                optimizer.step()
                assert np.isfinite([float(loss.detach()), float(norm)]).all()
                coverage[indices] += 1
                updates += 1
                training_sum += float(loss.detach()) * len(indices)
            assert np.all(coverage == epoch+1)
            if (epoch+1) % 2 == 0:
                measured = evaluate(adapter, real_state)
                curve.append(dict(pass_number=epoch+1, updates=updates,
                    fit_probe=float(measured['fit'].mean()), holdout=float(measured['holdout'].mean())))
            # Keep one latest complete-pass snapshot per condition, outside Git.
            # Fixed step/noise schedules plus optimizer state preserve the continuation boundary.
            recovery = a.output / 'recovery'
            recovery.mkdir(exist_ok=True)
            recovery_path = recovery / (condition+'.pt')
            native_subset = {name: p.detach().cpu().clone() for name, p in base.named_parameters() if p.requires_grad}
            atomic_torch_save(dict(format_version=1, run_id=RUN_ID, condition=condition,
                completed_passes=epoch+1, updates=updates, coverage=coverage,
                trainable_native=native_subset, adapter=adapter.state_dict(), optimizer=optimizer.state_dict(),
                source_sha256=SOURCE_SHA, source_state_sha256=initial, config_sha256=CONFIG_SHA,
                selection_sha256=selection['sha256'], data_sha256=file_sha256(a.output / 'data.json'),
                script_sha256=file_sha256(Path(__file__)), fit_seed=7,
                curve=curve, order_hashes=order_hashes, before=before,
                adapter_initial_sha256=adapter_initial, first_block_gradient=first_block_gradient), recovery_path)
            saved = torch.load(recovery_path, map_location='cpu', weights_only=False)
            assert saved['completed_passes'] == epoch+1 and saved['updates'] == updates
            assert np.array_equal(saved['coverage'], coverage)
            assert state_hash(saved['trainable_native']) == state_hash(native_subset)
            assert state_hash(saved['adapter']) == state_hash(adapter.state_dict())
            # Validate optimizer recovery against the current parameter grouping.
            optimizer.load_state_dict(saved['optimizer'])
            atomic_json(recovery / (condition+'.json'), dict(path=str(recovery_path),
                sha256=file_sha256(recovery_path), bytes=recovery_path.stat().st_size,
                completed_passes=epoch+1, updates=updates, source_sha256=SOURCE_SHA,
                selection_sha256=selection['sha256'], purpose='recovery_only_not_promoted'))
            atomic_json(a.output / (condition+'_progress.json'), dict(completed_passes=epoch+1, updates=updates,
                minimum_coverage=int(coverage.min()), maximum_coverage=int(coverage.max()), curve=curve,
                last_pass_training_loss=training_sum/960, created_at=utc_now()))
            print(json.dumps(dict(condition=condition, pass_number=epoch+1, updates=updates,
                last_pass_training_loss=training_sum/960, last_fixed_evaluation=curve[-1])), flush=True)
        assert updates == 600 and np.all(coverage == PASSES)
        frozen_names = [k for k in original if not parameter_allowed(k, len(base.blocks), unfreeze)]
        assert state_hash({k: base.state_dict()[k] for k in frozen_names}) == state_hash({k: original[k] for k in frozen_names})
        if unfreeze:
            prefix = f'blocks.{len(base.blocks)-1}.'
            assert state_hash({k:v for k,v in base.state_dict().items() if k.startswith(prefix)}) != state_hash({k:v for k,v in original.items() if k.startswith(prefix)})
        means = measured['holdout'].mean(0)
        episode_losses = [float(np.mean([value for value, row in zip(means, identities['holdout']) if row['episode'] == episode])) for episode in holdout_episodes]
        results[condition] = dict(curve=curve, episode_losses=episode_losses,
            holdout_losses_by_draw_and_window=measured['holdout'].tolist(),
            source_holdout_losses_by_draw_and_window=before['holdout'].tolist(),
            coverage=coverage.tolist(), order_hashes=order_hashes, updates=updates,
            initial_adapter_sha256=adapter_initial, final_adapter_sha256=state_hash(adapter.state_dict()),
            final_model_sha256=state_hash(base.state_dict()), frozen_weights_and_buffers_unchanged=True,
            final_block_first_gradient_norm=first_block_gradient)
        atomic_json(a.output / (condition+'_result.json'), results[condition])
    assert all(result['order_hashes'] == results[CONDITIONS[0]]['order_hashes'] for result in results.values())
    assert len({result['initial_adapter_sha256'] for result in results.values()}) == 1
    for mode in ('frozen', 'block'):
        assert names_by_condition[mode+'_image_only'] == names_by_condition[mode+'_image_state']
    atomic_json(a.output / 'summary.json', dict(status='complete_offline_flexibility_only',
        created_at=utc_now(), run_id=RUN_ID, new_conditions=list(MISSING), reused_conditions=list(REUSED),
        prior_manifest_sha256=file_sha256(a.prior_manifest), source_sha256=SOURCE_SHA, source_state_sha256=initial,
        config_sha256=CONFIG_SHA, selection_sha256=selection['sha256'],
        passes_per_fit=PASSES, updates_per_fit=600, condition_order=list(CONDITIONS), fit_seed=7,
        holdout_episode_order=holdout_episodes, conditions=results, trainable_base_names=names_by_condition,
        source_holdout_mean=float(curve_initial['holdout'].mean()),
        comparisons=contrasts({key: result['episode_losses'] for key, result in results.items()}),
        objective='Action flow only; zero clean/future slots; no world/SIGReg loss',
        evaluation_draws=EVALUATION_DRAWS, fit_loss_scope='Fixed128-window probe of960 trained windows',
        backbone_mode='Evaluation mode in all fits; gradients enabled only for specified subset',
        simulator_actions_executed=0, rollouts=0, deployable_checkpoints_saved=False,
        recovery_checkpoints_saved=True, checkpoint_purpose="recovery_only_not_promoted",
        seconds=time.monotonic()-tick, automatic_next_stage=False))


if __name__ == '__main__':
    main()
