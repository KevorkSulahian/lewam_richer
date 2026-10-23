"""Discarded TRAIN-only optimization, routing, normalization and readout diagnostics."""
from pathlib import Path
import argparse
import copy
import json
import os
import sys
import time

os.environ['CUBLAS_WORKSPACE_CONFIG'] = ':4096:8'
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import numpy as np
from lewam.rich_supervision.provenance import atomic_json, file_sha256, utc_now
from lewam.rich_supervision.rss_study import output_root, diagnostic_gate
from lewam.rich_supervision.square_corrections import source_root, SOURCE_SHA, CONFIG_SHA
from lewam.rich_supervision.reproducibility import rng_scope, state_hash


def main():
    import torch
    from torch.utils.data import default_collate
    from lewam.rich_supervision.square_training import Experiment
    from lewam.rich_supervision.datasets import QTrajectoryDataset
    from lewam.rich_supervision.transforms import stable_seed
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--storage', type=Path, required=True)
    p.add_argument('--attempt', required=True)
    a = p.parse_args()
    out = output_root(a.storage) / 'diagnostics' / a.attempt
    out.mkdir(parents=True, exist_ok=True)
    assert not (out / 'diagnostics.json').exists(), 'Never repeat a completed diagnostic'
    tick = time.monotonic()
    receipt = dict(created_at=utc_now(), checks={}, new_policy_rollouts=0,
        test_access=False, trained_checkpoints_saved=False, evidence_partition='TRAIN only',
        source_script_sha256=file_sha256(__file__))

    def save(phase):
        receipt.update(phase=phase, seconds=time.monotonic()-tick)
        atomic_json(out / 'progress.json', receipt)
        print(json.dumps(dict(phase=phase, seconds=receipt['seconds'])), flush=True)

    e = Experiment(a.storage)
    e.hook.remove()
    e.captured.clear()
    source = source_root(a.storage)
    assert file_sha256(source/'lewam_best.pt') == SOURCE_SHA
    assert file_sha256(source/'lewam_config.json') == CONFIG_SHA
    config = json.loads((source/'lewam_config.json').read_text())
    assert config == e.model_cfg
    original = torch.load(source/'lewam_best.pt', map_location='cpu', weights_only=True)
    e.model.load_state_dict(original, strict=True)
    e.model.eval()
    receipt['source'] = dict(file_sha256=SOURCE_SHA, config_sha256=CONFIG_SHA,
        state_sha256=state_hash(original), prepared_manifest_sha256=file_sha256(e.prepared/'manifest.json'))
    receipt['checks']['source_identity'] = True
    native = e.datasets['train']
    wrapped = QTrajectoryDataset(native, e.bank, seed=7, epoch=0, training=False)
    inventory = {r['episode_id']: r for r in e.split['episodes']}
    demos = sorted(e.split['partitions']['train'], key=lambda k: stable_seed(20261024, k, 'probe-partition'))
    assert len(demos) == 120
    firsts = native.ep_starts[native.possible_starts].numpy()
    rows = native.frame_starts[native.possible_starts].numpy()
    chosen = {}
    for demo in demos:
        entry = inventory[demo]
        indices = np.flatnonzero((firsts == entry['offset']) & (rows < entry['offset']+entry['length']-10))
        assert len(indices) >= 12
        chosen[demo] = indices[np.linspace(0, len(indices)-1, 12).astype(int)].tolist()
    tiny_indices = [chosen[d][5] for d in demos[:8]]
    batch, meta = default_collate([wrapped[i] for i in tiny_indices])
    assert batch[0].shape == (8, 2, 3, 202, 202) and batch[2].shape == (8, 10, 7)
    assert batch[3].bool().all() and batch[5].bool().all()
    for j, row in enumerate(meta['row'].tolist()):
        for slot, r in enumerate(meta['frame_rows'][j].tolist()):
            top, left = meta['crop_offsets'][j, slot].tolist()
            actual = batch[0][j, slot] if slot < 2 else batch[4][j, slot-2]
            assert torch.equal(actual, e.frames[r, :, top:top+202, left:left+202])
        target = (e.raw[row:row+10]-np.asarray(e.stats['action_mean']))/np.asarray(e.stats['action_std'])
        assert np.allclose(batch[2][j].float().numpy(), target, atol=.004, rtol=.001)
    receipt['checks'].update(train_only=True, sample_alignment=True)
    receipt['tiny_rows'] = meta['row'].tolist()
    receipt['tiny_demos'] = demos[:8]
    receipt['probe_partitions'] = dict(fit=demos[:96], development=demos[96:108], audit=demos[108:])

    def history(b):
        pixels = b[0].cuda().float()
        shape = pixels.shape
        normalized = (pixels.reshape(-1, *shape[-3:])/255.-e.native._IMG_MEAN.cuda())/e.native._IMG_STD.cuda()
        return e.model.encode(normalized).reshape(shape[0], 2, -1)

    def actions(b):
        with torch.no_grad(), rng_scope(63117, 'cuda'):
            return e.model.predict_actions(history(b), b[1].cuda()).detach().cpu()

    with torch.no_grad(), rng_scope(713, 'cuda'):
        z = history(batch)
        size = len(z)
        clean = batch[2][:, :e.model.n_clean_actions].cuda().float()
        noisy_a = torch.randn_like(batch[2].cuda().float())
        noisy_s = torch.randn(size, e.model.n_state_tokens, e.model.z_dim, device='cuda')
        tau = torch.full((size,), .5, device='cuda')
        def forward(c, s, zh=z):
            return e.model.forward_mot(zh, batch[1].cuda(), c, noisy_a, s, tau, tau)
        aa, ss = forward(clean, noisy_s)
        ac, sc = forward(clean+3., noisy_s)
        ast, _ = forward(clean, noisy_s+3.)
        ah, _ = forward(clean, noisy_s, z.flip(0))
        routing = dict(action_change_clean_target=float((aa-ac).abs().max()),
            state_change_clean_target=float((ss-sc).abs().max()),
            action_change_future_slot=float((aa-ast).abs().max()),
            action_change_history=float((aa-ah).abs().max()))
        assert routing['action_change_clean_target'] < 1e-6
        assert routing['action_change_future_slot'] < 1e-6
        assert routing['state_change_clean_target'] > 1e-6 and routing['action_change_history'] > 1e-6
    receipt['routing'] = routing
    receipt['checks']['routing'] = True
    parity = []
    for _ in range(2):
        e.model.zero_grad(set_to_none=True)
        with rng_scope(441, 'cuda'):
            loss, terms, n = e.native.run_batch(batch, e.model, None, e.sigreg, e.cfg, 'cuda', False)
        loss.backward()
        grads = {k: p.grad for k, p in e.model.named_parameters() if p.grad is not None}
        assert all(torch.isfinite(v).all() for v in grads.values())
        norms = {name: float(sum(v.square().sum() for k,v in grads.items() if k.startswith(prefix)).sqrt())
                 for name,prefix in [('encoder', 'encoder.'), ('transformer', 'mot.')] if any(k.startswith(prefix) for k in grads)}
        assert norms['encoder'] > 0
        parity.append(dict(loss=terms, gradients_sha256=state_hash(grads), norms=norms))
    assert parity[0] == parity[1]
    receipt['parity'] = parity[0]
    receipt['checks'].update(native_parity=True, finite_gradients=True)
    save('native_contracts_passed')

    # A factorial swap separates internal BN buffers from parameters, on TRAIN inputs.
    bn_keys = {k for k in original if k.endswith(('running_mean', 'running_var', 'num_batches_tracked'))}
    assert bn_keys
    audit_indices = [chosen[d][j] for d in demos[:8] for j in (1, 4, 7, 10)]
    bn_batch, _ = default_collate([wrapped[i] for i in audit_indices])
    frozen_output = actions(bn_batch)
    bn_results = []
    hashes = {'control': 'e9a831a4c601e86ab5bd26c03257c24b8f21925a26ec2522aa4e7ef70a7ec4b4',
              'corrective': '1b7c82f9c1753cb87f49849d4163a9916102058d5df8d6c35c5a692cafbe53ee'}
    for arm, sha in hashes.items():
        path = a.storage/'checkpoints'/f'square_{arm}_square-corrections-20261023-v1'/'pass_20.pt'
        assert file_sha256(path) == sha
        tuned = torch.load(path, map_location='cpu', weights_only=True)
        assert set(tuned) == set(original)
        for weights_name, weights in [('source', original), ('tuned', tuned)]:
            for buffers_name, buffers in [('source', original), ('tuned', tuned)]:
                mixed = {k: buffers[k] if k in bn_keys else v for k,v in weights.items()}
                e.model.load_state_dict(mixed, strict=True)
                prediction = actions(bn_batch)
                bn_results.append(dict(arm=arm, weights=weights_name, bn_buffers=buffers_name,
                    normalized_action_rmse_from_frozen=float((prediction-frozen_output).square().mean().sqrt()),
                    normalized_action_rmse_from_demo=float((prediction-bn_batch[2].float()).square().mean().sqrt()),
                    checkpoint_sha256=sha))
    receipt['batchnorm'] = dict(keys=sorted(bn_keys), rows=32, records=bn_results,
        interpretation='Counterfactual output sensitivity on TRAIN inputs, not measured task-success recovery')
    e.model.load_state_dict(original, strict=True)
    save('batchnorm_factorial_complete')

    # Discarded action-only memorization diagnostic. Fixed BN/dropout mode and targets.
    cfg = copy.deepcopy(e.cfg)
    cfg.train.w_dyn = 0.
    cfg.train.w_reg = 0.
    cfg.train.w_idm = 0.
    optimizer = torch.optim.AdamW(e.model.parameters(), lr=1e-4, weight_decay=0.)
    seeds = (8801, 8802, 8803, 8804)
    def tiny_score():
        vals = []
        with torch.no_grad():
            for seed in seeds:
                with rng_scope(seed, 'cuda'):
                    loss, _, _ = e.native.run_batch(batch, e.model, None, e.sigreg, cfg, 'cuda', False)
                vals.append(float(loss))
        return float(np.mean(vals))
    tiny_history = [dict(step=0, fixed_noise_action_loss=tiny_score())]
    for step in range(400):
        optimizer.zero_grad(set_to_none=True)
        with rng_scope(seeds[step % len(seeds)], 'cuda'):
            loss, _, _ = e.native.run_batch(batch, e.model, None, e.sigreg, cfg, 'cuda', False)
        assert torch.isfinite(loss)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(e.model.parameters(), 1., error_if_nonfinite=True)
        optimizer.step()
        if (step+1) % 50 == 0:
            tiny_history.append(dict(step=step+1, fixed_noise_action_loss=tiny_score()))
            receipt['tiny_history'] = tiny_history
            save('tiny_memorization')
    parameters = dict(e.model.named_parameters())
    changes = {k: float((v.detach().cpu()-original[k]).abs().max()) for k,v in parameters.items()}
    receipt['parameter_changes'] = dict(changed=sum(v > 0 for v in changes.values()), total=len(changes),
        encoder_max=max(v for k,v in changes.items() if k.startswith('encoder.')),
        nonencoder_max=max(v for k,v in changes.items() if not k.startswith('encoder.')))
    receipt['checks']['parameter_updates'] = bool(receipt['parameter_changes']['encoder_max'] > 0 and receipt['parameter_changes']['nonencoder_max'] > 0)
    ratio = tiny_history[-1]['fixed_noise_action_loss']/tiny_history[0]['fixed_noise_action_loss']
    receipt['tiny_memorization'] = dict(final_initial_ratio=ratio, gate_maximum=.5, steps=400,
        objective='native action-only fixed-noise memorization; model.eval(); no task/generalization claim')
    receipt['checks']['tiny_memorization'] = bool(ratio <= .5)
    e.model.load_state_dict(original, strict=True)
    assert state_hash(e.model.state_dict()) == receipt['source']['state_sha256']
    del optimizer
    save('tiny_complete_source_restored')

    # Equal-capacity linear readouts: frozen native visual history versus simulator state.
    # TRAIN is divided by whole trajectory; the native policy previously saw all TRAIN.
    import h5py
    with h5py.File(e.prepared/'square.h5','r') as h:
        sim = np.asarray(h['state'])
    features = {'visual': [], 'privileged': []}
    targets, labels = [], []
    for demo in demos:
        b, m = default_collate([wrapped[i] for i in chosen[demo]])
        with torch.no_grad():
            visual = history(b).flatten(1).cpu().numpy()
        histrows = m['frame_rows'][:, :2].numpy()
        privileged = np.concatenate([sim[histrows, 1:].reshape(12, -1),
                                     e.geometry[histrows].numpy().reshape(12, -1)], axis=1)
        assert privileged.shape[1] <= visual.shape[1]
        features['visual'].append(visual)
        features['privileged'].append(np.pad(privileged, ((0,0),(0,visual.shape[1]-privileged.shape[1]))))
        targets.append(b[2][:,:5].float().numpy().reshape(12,-1))
        labels.extend([demo]*12)
    targets = np.concatenate(targets).astype(np.float64)
    labels = np.asarray(labels)
    fit = np.isin(labels, demos[:96]); dev = np.isin(labels, demos[96:108]); audit = np.isin(labels, demos[108:])
    results = []
    baseline = targets[fit].mean(0)
    for kind, chunks in features.items():
        x = np.concatenate(chunks).astype(np.float64)
        mean, std = x[fit].mean(0), np.maximum(x[fit].std(0), 1e-6)
        x = np.column_stack([(x-mean)/std, np.ones(len(x))])
        xt = torch.from_numpy(x[fit]); yt = torch.from_numpy(targets[fit]-baseline)
        gram = xt.T@xt; rhs = xt.T@yt; candidates = []
        for alpha in (.1, 1., 10.):
            coef = torch.linalg.solve(gram + alpha*torch.eye(gram.shape[0], dtype=gram.dtype), rhs).numpy()
            prediction = x@coef+baseline
            candidates.append((float(np.mean((prediction[dev]-targets[dev])**2)), alpha, prediction))
        score, alpha, prediction = min(candidates, key=lambda r: (r[0], r[1]))
        results.append(dict(kind=kind, selected_ridge_alpha=alpha, development_mse=score,
            audit_mse=float(np.mean((prediction[audit]-targets[audit])**2)),
            fit_mse=float(np.mean((prediction[fit]-targets[fit])**2)),
            audit_per_demo={d: float(np.mean((prediction[labels==d]-targets[labels==d])**2)) for d in demos[108:]}))
    receipt['observability_readouts'] = dict(records=results,
        mean_action_baseline_audit_mse=float(np.mean((targets[audit]-baseline)**2)),
        rows=len(targets), fit_demos=96, development_demos=12, audit_demos=12,
        limitation='Frozen representation readouts with unequal information; not an end-to-end vision capacity test, privileged policy, or causal proof of missing pixels. All groups were in original policy TRAIN.')
    receipt.update(status='complete', gate=diagnostic_gate(receipt), completed_at=utc_now(), seconds=time.monotonic()-tick)
    atomic_json(out/'diagnostics.json', receipt)
    print(json.dumps(dict(status=receipt['status'], gate=receipt['gate'], seconds=receipt['seconds'])), flush=True)


if __name__ == '__main__':
    main()
