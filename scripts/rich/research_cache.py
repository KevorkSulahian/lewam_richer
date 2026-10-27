"""Build the bounded local TRAIN-only information cache; never submit cloud jobs."""
from pathlib import Path
from collections import defaultdict
import argparse
import hashlib
import json
import os
import resource
import sys
import time

os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from lewam.rich_supervision.provenance import file_sha256, utc_now
from lewam.rich_supervision.research_cache import prepare_contract, verify_contract
from lewam.rich_supervision.research_program import cache_identity
from lewam.rich_supervision.splits import content_hash
from scripts.rich.research_program import write_new


def required_assets(contract):
    cases = {row['case_id'] for row in contract['windows'] if row['source'] == 'corrective'}
    return {name: row for name, row in contract['assets'].items()
            if name in {'lewam_best.pt', 'lewam_config.json'} or name.removesuffix('.npz') in cases}


def fetch(contract, assets):
    import modal
    assets.mkdir(parents=True, exist_ok=True)
    volume = modal.Volume.from_name('lewam-rich-supervision-storage', create_if_missing=False)
    rows = {}
    for name, source in required_assets(contract).items():
        path = assets/name
        if path.exists():
            if file_sha256(path) != source['sha256']:
                raise ValueError(f'Existing asset hash mismatch: {name}')
        else:
            with path.open('xb') as handle:
                for chunk in volume.read_file(source['volume_path']):
                    handle.write(chunk)
            if file_sha256(path) != source['sha256']:
                raise ValueError(f'Downloaded asset hash mismatch: {name}')
        rows[name] = dict(**source, bytes=path.stat().st_size)
    write_new(assets/'fetch_receipt.json', dict(created_at=utc_now(), assets=rows,
        volume='lewam-rich-supervision-storage', operation='read_file', new_cloud_jobs=0))


def verify_inputs(contract, assets, dataset):
    expected = dict(dataset=contract['dataset_sha256'],
                    **{name: row['sha256'] for name, row in required_assets(contract).items()})
    paths = dict(dataset=Path(dataset), **{name: assets/name for name in required_assets(contract)})
    result = {}
    for name, path in paths.items():
        if not path.is_file():
            raise ValueError(f'Missing input: {path}')
        actual = file_sha256(path)
        if actual != expected[name]:
            raise ValueError(f'Input hash mismatch: {name}')
        result[name] = dict(path=str(path.resolve()), sha256=actual, bytes=path.stat().st_size)
    return result


def save_npz(path, arrays):
    import numpy as np
    with path.open('xb') as handle:
        np.savez_compressed(handle, **arrays)


def feature_metadata(contract, config, normalization_sha256, source_revision):
    common = dict(dataset_sha256=contract['dataset_sha256'], checkpoint_sha256=contract['assets']['lewam_best.pt']['sha256'],
        encoder_config=config, preprocessing=contract['preprocessing'], views=['agentview'],
        history_len=config['history_len'], history_stride=config['history_stride'],
        split_sha256=contract['split']['sha256'], normalization_sha256=normalization_sha256,
        source_revision=source_revision)
    result = {}
    for name in contract['feature_definitions']:
        privileged = name == 'privileged_state'
        transformer = name.startswith('transformer_')
        meta = dict(common, feature_stage=name, input_fields=['object_pose', 'native_grasp'] if privileged else ['rgb'],
            conditioning='privileged_diagnostic' if privileged else 'deployment_fixed_noise' if transformer else 'observations_only',
            summary=contract['feature_definitions'][name])
        meta['cache_key'] = cache_identity(meta)
        result[name] = meta
    return result


def publish_caches(contract, output, rows, features, config, source_revision):
    import numpy as np
    from lewam.train.utils import _IMG_MEAN, _IMG_STD
    normalization = dict(image_mean=_IMG_MEAN.tolist(), image_std=_IMG_STD.tolist(),
                         action_mean=config['action_mean'], action_std=config['action_std'])
    normalization_sha256 = content_hash(normalization)
    metadata = feature_metadata(contract, config, normalization_sha256, source_revision)
    split_path = output/'split.json'
    write_new(split_path, contract['split'])
    identities = dict(episode_ids=np.asarray([r['episode_id'] for r in rows]),
        case_ids=np.asarray([r['case_id'] for r in rows]), steps=np.asarray([r['step'] for r in rows], dtype=np.int64),
        sources=np.asarray([r['source'] for r in rows]), partitions=np.asarray([r['partition'] for r in rows]))
    feature_arrays = {name: np.stack(values).astype(np.float32) for name, values in features.items()}
    specifications = {
        'geometry': dict(task_type='regression', keep=np.ones(len(rows), dtype=bool),
            targets=np.stack([r['geometry'] for r in rows]).astype(np.float32),
            previous=np.stack([r['previous_geometry'] for r in rows]).astype(np.float32)),
        'stage': dict(task_type='classification', keep=np.ones(len(rows), dtype=bool),
            targets=np.asarray([r['stage'] for r in rows], dtype=np.float32)[:, None], previous=None),
        'corrective_action': dict(task_type='regression', keep=np.asarray([r['source'] == 'corrective' for r in rows]),
            targets=np.stack([r['action'] for r in rows]).astype(np.float32),
            previous=np.stack([r['previous_action'] for r in rows]).astype(np.float32)),
    }
    receipts = {}
    for name, spec in specifications.items():
        keep = spec['keep']
        arrays = {key: value[keep] for key, value in {**identities, **feature_arrays}.items()}
        arrays['targets'] = spec['targets'][keep]
        arrays['valid'] = np.ones(arrays['targets'].shape, dtype=bool)
        if spec['previous'] is not None:
            arrays['previous_targets'] = spec['previous'][keep]
        array_name = name+'.npz'
        save_npz(output/array_name, arrays)
        manifest = dict(version='lewam-feature-cache-v2', evidence_kind='real',
            diagnostic_contract_sha256=contract['contract_sha256'], target=name, task_type=spec['task_type'],
            arrays=array_name, arrays_sha256=file_sha256(output/array_name), split='split.json',
            split_file_sha256=file_sha256(split_path), features=metadata, rows=int(keep.sum()),
            target_definition=contract['targets'][name], source_pretraining_exposure=contract['split']['source_pretraining_exposure'])
        if name == 'stage':
            manifest['class_names'] = list(contract['stage_names'])
        write_new(output/(name+'_manifest.json'), manifest)
        receipts[name] = dict(rows=int(keep.sum()), arrays_sha256=manifest['arrays_sha256'],
                              manifest_sha256=file_sha256(output/(name+'_manifest.json')))
    return receipts


def run(contract, assets, dataset, output, device):
    import h5py
    import numpy as np
    import torch
    from torch.nn import functional as F
    from torch.utils.data import DataLoader
    from lewam.models.lewam import build_model
    from lewam.train.datasets import TrajectoryDataset
    from lewam.train.utils import _IMG_MEAN, _IMG_STD
    from lewam.rich_supervision.reproducibility import state_hash
    from lewam.rich_supervision.research_models import ResearchLeWAM, capture_representations
    from lewam.rich_supervision.research_program import resolve_config
    from lewam.rich_supervision.square_runtime import SquareRuntime
    from lewam.rich_supervision.square_corrections import task_parts

    evidence = verify_inputs(contract, assets, dataset)
    torch.set_num_threads(4)
    torch.set_num_interop_threads(4)
    torch.manual_seed(contract['fixed_noise_seed'])
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    if device == 'cuda' and not torch.cuda.is_available():
        raise RuntimeError('CUDA requested but unavailable')
    config = json.loads((assets/'lewam_config.json').read_text())
    original = torch.load(assets/'lewam_best.pt', map_location='cpu', weights_only=True)
    native = build_model(config)
    native.load_state_dict(original, strict=True)
    config = dict(config, num_views=config.get('num_views', 1))
    wrapper = ResearchLeWAM(resolve_config(config, dict(id='cache', extension=dict(auxiliary_dim=12)))).to(device).eval()
    wrapper.native.load_state_dict(original, strict=True)
    wrapper.native.encoder.crop_size = None
    initial_hash = state_hash(wrapper.state_dict())
    mean, std = torch.tensor(config['action_mean']), torch.tensor(config['action_std'])
    noise_generator = torch.Generator().manual_seed(contract['fixed_noise_seed'])

    grouped = defaultdict(list)
    for row in contract['windows']:
        grouped[(row['source'], row['case_id'])].append(row)
    features = {name: [] for name in contract['feature_definitions']}
    rows = []
    runtime = None
    with h5py.File(dataset, 'r') as raw:
        runtime = SquareRuntime(json.loads(raw['data'].attrs['env_args']))
        try:
            for index, ((source, case_id), case_rows) in enumerate(grouped.items(), 1):
                episode_id = case_rows[0]['episode_id']
                group = raw['data'][episode_id]
                states = np.asarray(group['states'])
                ordinary_actions = np.asarray(group['actions'])
                trace = None
                if source == 'ordinary':
                    actions = ordinary_actions
                    if len(states) != len(actions) or len(states) != case_rows[0]['length']:
                        raise ValueError('Ordinary source length mismatch')
                    runtime.reset(group.attrs['model_file'], states[0])
                else:
                    trace_path = assets/(case_id+'.npz')
                    trace = np.load(trace_path, allow_pickle=False)
                    n = case_rows[0]['length']-1
                    if trace['pixels'].shape != (n+1, 224, 224, 3) or trace['actions'].shape != (n, 7) or trace['states'].shape != (n, 45):
                        raise ValueError(f'Corrective trace alignment mismatch: {case_id}')
                    takeover = case_rows[0]['takeover_step']
                    takeover_sha = hashlib.sha256(np.ascontiguousarray(trace['states'][takeover])).hexdigest()
                    if takeover_sha != contract['corrections'][case_id]['takeover_state_sha256']:
                        raise ValueError(f'Corrective takeover state mismatch: {case_id}')
                    actions = np.concatenate([trace['actions'], np.zeros((1, 7), dtype=np.float32)])
                    states = np.concatenate([trace['states'], trace['post_states'][-1:]])
                    runtime.reset(group.attrs['model_file'], states[0])
                class RecordedFrames:
                    def __init__(self):
                        self.cache = {}

                    def __getitem__(self, indices):
                        result = []
                        for row in np.asarray(indices).reshape(-1):
                            row = int(row)
                            if row not in self.cache:
                                if source == 'ordinary':
                                    runtime.restore(states[row])
                                    pixels = runtime.image()
                                else:
                                    pixels = trace['pixels'][row]
                                self.cache[row] = torch.from_numpy(np.ascontiguousarray(pixels[11:213, 11:213])).permute(2, 0, 1).contiguous()
                            result.append(self.cache[row])
                        return torch.stack(result)

                frames = RecordedFrames()
                starts = [row['step'] for row in case_rows]
                normalized = ((torch.from_numpy(np.asarray(actions)).float()-mean)/std).half()
                data = TrajectoryDataset(frames, normalized, torch.tensor(starts), torch.zeros(len(starts), dtype=torch.long),
                    len(actions)-1-torch.tensor(starts), torch.arange(len(starts)), 2, 1, 10, 1, 5, 'none', 10)
                loaded = next(iter(DataLoader(data, batch_size=len(starts), shuffle=False, num_workers=0)))
                if len(loaded) != 8:
                    raise ValueError('Unexpected native trajectory tuple')
                _, _, nut_id, _, nut = task_parts(runtime.env.env)
                runtime.restore(states[0])
                initial_height = float(runtime.env.env.sim.data.body_xpos[nut_id][2])
                for i, row in enumerate(case_rows):
                    start = row['step']
                    history = [max(0, start-1), start]
                    torch.testing.assert_close(loaded[0][i], frames[history], rtol=0, atol=0)
                    torch.testing.assert_close(loaded[1][i], torch.tensor([start == 0, False]), rtol=0, atol=0)
                    valid = min(10, len(actions)-1-start)
                    torch.testing.assert_close(loaded[2][i, :valid], normalized[start:start+valid].float(), rtol=0, atol=0)
                    torch.testing.assert_close(loaded[3][i].bool(), torch.arange(10) < valid, rtol=0, atol=0)
                    torch.testing.assert_close(loaded[4][i], frames[[start+5]], rtol=0, atol=0)
                    labels = []
                    for previous in (False, True):
                        step = max(0, start-1) if previous else start
                        runtime.restore(states[step])
                        task = runtime.env.env
                        geometry = runtime.geometry()
                        grasp = bool(task._check_grasp(task.robots[0].gripper, nut.contact_geoms))
                        height = float(task.sim.data.body_xpos[nut_id][2])
                        raised = grasp and height-initial_height >= .04
                        on_peg = bool(task._check_success())
                        labels.append((geometry, grasp, raised, on_peg))
                    geometry, grasp, raised, on_peg = labels[1]
                    row = dict(row, geometry=labels[1][0], previous_geometry=labels[0][0],
                        stage=3 if on_peg else 2 if raised else 1 if grasp else 0,
                        action=np.asarray(actions[start], dtype=np.float32),
                        previous_action=np.asarray(actions[start-1] if start else np.zeros(7), dtype=np.float32),
                        privileged_state=np.asarray(states[start], dtype=np.float32))
                    rows.append(row)
                images = ((loaded[0].float().to(device)/255-_IMG_MEAN.to(device))/_IMG_STD.to(device)).unsqueeze(1)
                history_pad = loaded[1].to(device)
                noise = torch.randn(len(starts), 10, 7, generator=noise_generator).to(device)
                with torch.no_grad(), capture_representations(wrapper) as captured:
                    prediction = wrapper.predict_actions(images, history_pad, action_noise=noise)
                if not torch.isfinite(prediction).all():
                    raise ValueError('Nonfinite fixed-noise deployment prediction')
                batch = len(starts)
                trunk = captured['trunk'].reshape(batch, 2, *captured['trunk'].shape[1:])[:, 1]
                keypoints = captured['kp_conv'].reshape(batch, 2, *captured['kp_conv'].shape[1:])[:, 1]
                features['trunk_mean'].extend(trunk.mean((2, 3)).cpu().numpy())
                features['trunk_grid_2x2'].extend(F.adaptive_avg_pool2d(trunk, (2, 2)).flatten(2).transpose(1, 2).reshape(batch, -1).cpu().numpy())
                features['keypoint_mean'].extend(keypoints.mean((2, 3)).cpu().numpy())
                features['keypoint_maps'].extend(keypoints.flatten(1).cpu().numpy())
                features['preprojector'].extend(captured['preprojector'].reshape(batch, 2, -1)[:, 1].cpu().numpy())
                features['latent'].extend(captured['latent'].reshape(batch, 2, -1)[:, 1].cpu().numpy())
                for layer in range(len(wrapper.native.blocks)):
                    value = captured[f'transformer_{layer}'][:, wrapper.native.token_indices['hist'][-1]]
                    features[f'transformer_{layer}'].extend(value.cpu().numpy())
                features['privileged_state'].extend(np.stack([row['privileged_state'] for row in rows[-batch:]]))
                if trace is not None:
                    trace.close()
                print(f'[{index}/{len(grouped)}] {source} {case_id}: {batch} windows', flush=True)
        finally:
            runtime.close()
    if state_hash(wrapper.state_dict()) != initial_hash:
        raise ValueError('Source model changed during feature extraction')
    code_paths = ['scripts/rich/research_cache.py', 'lewam/rich_supervision/research_cache.py',
                  'lewam/rich_supervision/research_models.py', 'lewam/rich_supervision/research_probes.py']
    source_revision = content_hash({path: file_sha256(ROOT/path) for path in code_paths})
    receipts = publish_caches(contract, output, rows, features, config, source_revision)
    write_new(output/'inputs.json', dict(files=evidence, source_state_sha256=initial_hash,
        strict_source_reload=True, model_unchanged=True, loader_tuple_length=8,
        native_alignment_checks='every cached window', simulator_actions=0))
    return dict(status='completed_real_feature_cache', device=device,
        hardware=torch.cuda.get_device_name() if device == 'cuda' else 'CPU', torch_version=torch.__version__,
        cuda_version=torch.version.cuda, windows=len(rows), caches=receipts,
        peak_rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024,
        policy_optimizer_updates=0, scored_rollouts=0, simulator_actions=0, cloud_jobs=0)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=['plan', 'fetch', 'run'])
    parser.add_argument('--contract', type=Path, required=True)
    parser.add_argument('--mode', choices=['full', 'smoke'], default='full')
    parser.add_argument('--assets', type=Path)
    parser.add_argument('--dataset', type=Path)
    parser.add_argument('--output', type=Path)
    parser.add_argument('--device', choices=['cpu', 'cuda'], default='cuda')
    args = parser.parse_args()
    if args.stage == 'plan':
        write_new(args.contract, prepare_contract(ROOT, mode=args.mode))
        return
    contract = json.loads(args.contract.read_text())
    verify_contract(contract, ROOT, mode=args.mode)
    if args.assets is None:
        parser.error('--assets is required')
    if args.stage == 'fetch':
        fetch(contract, args.assets)
        return
    if args.output is None or args.dataset is None:
        parser.error('--output and --dataset are required')
    args.output.mkdir(parents=True, exist_ok=False)
    started = time.monotonic()
    write_new(args.output/'invocation.json', dict(created_at=utc_now(), contract_sha256=contract['contract_sha256'],
        contract=str(args.contract.resolve()), mode=args.mode, sources={path: file_sha256(ROOT/path) for path in (
            'scripts/rich/research_cache.py', 'lewam/rich_supervision/research_cache.py',
            'lewam/rich_supervision/research_models.py', 'lewam/rich_supervision/research_probes.py')}))
    try:
        import signal
        def timeout(signum, frame):
            raise TimeoutError('Local cache extraction deadline')
        signal.signal(signal.SIGALRM, timeout)
        signal.alarm(14400)
        result = run(contract, args.assets, args.dataset, args.output, args.device)
    except Exception as exc:
        write_new(args.output/'failure.json', dict(status='failed_real_feature_cache', created_at=utc_now(),
            error=f'{type(exc).__name__}: {exc}', seconds=time.monotonic()-started,
            cloud_jobs=0, simulator_actions=0, automatic_next_stage=False))
        raise
    finally:
        signal.alarm(0)
    files = {p.name: file_sha256(p) for p in args.output.iterdir() if p.is_file()}
    write_new(args.output/'summary.json', dict(result, created_at=utc_now(), seconds=time.monotonic()-started,
        files=files, local_readback_verified=True, automatic_next_stage=False))
    print(json.dumps(result))


if __name__ == '__main__':
    main()
