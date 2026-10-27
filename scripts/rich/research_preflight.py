"""Prepare, read saved inputs, or run a bounded LOCAL native preflight. No cloud jobs."""
from pathlib import Path
import argparse
import json
import os
import sys
import time

os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from lewam.rich_supervision.provenance import file_sha256, utc_now
from lewam.rich_supervision.research_preflight import (
    prepare_contract, verify_contract, verify_assets, selected_starts, validate_trace, gradient_summary,
)
from scripts.rich.research_program import write_new


def fetch(contract, directory):
    """Volume read API only; no function, app, image build, or remote command."""
    import modal
    directory.mkdir(parents=True, exist_ok=False)
    volume = modal.Volume.from_name('lewam-rich-supervision-storage', create_if_missing=False)
    rows = {}
    for name, source in contract['assets'].items():
        path = directory/name
        with path.open('xb') as handle:
            for chunk in volume.read_file(source['volume_path']):
                handle.write(chunk)
        if file_sha256(path) != source['sha256']:
            raise ValueError(f'Download hash mismatch; preserved partial input: {name}')
        rows[name] = dict(**source, bytes=path.stat().st_size)
    write_new(directory/'readback.json', dict(created_at=utc_now(), assets=rows,
        volume='lewam-rich-supervision-storage', operation='read_file', new_cloud_jobs=0))


def run(contract, assets, dataset, output, device):
    import h5py
    import numpy as np
    import torch
    from torch.utils.data import DataLoader
    from lewam.models.lewam import build_model
    from lewam.models.module import SIGReg
    from lewam.train.datasets import TrajectoryDataset
    from lewam.train.utils import _IMG_MEAN, _IMG_STD
    from lewam.rich_supervision.reproducibility import state_hash
    from lewam.rich_supervision.research_models import ResearchLeWAM, capture_representations
    from lewam.rich_supervision.research_program import resolve_config
    from lewam.rich_supervision.square_runtime import SquareRuntime

    evidence = verify_assets(contract, assets, dataset)
    torch.set_num_threads(4); torch.set_num_interop_threads(4)
    torch.manual_seed(20261027)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    if device == 'cuda' and not torch.cuda.is_available():
        raise RuntimeError('Requested CUDA unavailable; do not silently change execution device')
    config = json.loads((assets/'lewam_config.json').read_text())
    required = dict(history_len=2, history_stride=1, num_actions_pred=10, num_states_pred=1,
                    fs=5, goal_type='none')
    if any(config.get(k) != v for k,v in required.items()):
        raise ValueError('Saved source configuration differs from miniature temporal contract')
    original = torch.load(assets/'lewam_best.pt', map_location='cpu', weights_only=True)
    native = build_model(config).to(device).eval()
    native.load_state_dict(original, strict=True)
    native.encoder.crop_size = None
    source_hash = state_hash(native.state_dict())
    # Defaults absent from legacy serialized configs are build_model defaults.
    config = dict(config, num_views=config.get('num_views', 1))
    wrapper = ResearchLeWAM(resolve_config(config, dict(id='preflight', extension=dict(auxiliary_dim=12)))).to(device).eval()
    wrapper.native.load_state_dict(original, strict=True)
    wrapper.native.encoder.crop_size = None
    wrapper_hash = state_hash(wrapper.state_dict())
    mean, std = torch.tensor(config['action_mean']), torch.tensor(config['action_std'])
    if mean.shape != (7,) or std.shape != (7,) or not torch.isfinite(mean).all() or not torch.isfinite(std).all() or not (std > 0).all():
        raise ValueError('Invalid saved action normalization')
    checkpoints = dict(source_state_sha256=source_hash, strict_source_reload=True,
                       strict_research_native_initialization=True)
    write_new(output/'inputs.json', dict(files=evidence, config=config, **checkpoints))

    runtime = None
    with h5py.File(dataset,'r') as raw, np.load(assets/'progress.npz',allow_pickle=False) as trace:
        validate_trace(trace, contract)
        group = raw['data'][contract['episode_id']]
        states, actions = np.asarray(group['states']), np.asarray(group['actions'])
        if len(states) != len(actions):
            raise ValueError('Ordinary saved state/action lengths differ')
        runtime = SquareRuntime(json.loads(raw['data'].attrs['env_args']))
        try:
            first = runtime.reset(group.attrs['model_file'], states[0])
            np.testing.assert_array_equal(runtime.state(), states[0])
            # Exactly one recorded action, with no success metric retained or scored.
            runtime.env.step(actions[0])
            if not np.isfinite(runtime.state()).all():
                raise ValueError('Nonfinite state after one native action')
            runtime.restore(states[0])
            np.testing.assert_array_equal(runtime.state(), states[0])
            np.testing.assert_array_equal(runtime.image(), first)
            write_new(output/'simulator.json', dict(status='passed', simulator_actions=1,
                state_restore_exact=True, local_pixel_restore_exact=True, historical_pixel_parity='not_tested',
                renderer=os.environ.get('MUJOCO_GL'), scored_rollouts=0))

            class RecordedFrames:
                def __init__(self, source):
                    self.source, self.cache = source, {}

                def __getitem__(self, rows):
                    result = []
                    for row in np.asarray(rows).reshape(-1):
                        row = int(row)
                        if row not in self.cache:
                            if self.source == 'ordinary':
                                runtime.restore(states[row]); pixels = runtime.image()
                            else:
                                pixels = trace['pixels'][row]
                            self.cache[row] = torch.from_numpy(np.ascontiguousarray(pixels[11:213,11:213])).permute(2,0,1).contiguous()
                        result.append(self.cache[row])
                    return torch.stack(result)

            batches, identities = [], []
            # RSS preparation appends a terminal image and a dummy action row.
            corrective_actions = np.concatenate([trace['actions'],np.zeros((1,7),dtype=np.float32)])
            for source, raw_actions in [('ordinary',actions),('corrective',corrective_actions)]:
                n = len(raw_actions)
                starts = selected_starts(n, None if source == 'ordinary' else contract['takeover_step'])
                frames = RecordedFrames(source)
                normalized = ((torch.from_numpy(np.array(raw_actions)).float()-mean)/std).half()
                frame_starts = torch.tensor(starts)
                data = TrajectoryDataset(frames,normalized,frame_starts,torch.zeros(2,dtype=torch.long),
                    n-1-frame_starts,torch.arange(2),2,1,10,1,5,'none',10)
                loaded = next(iter(DataLoader(data,batch_size=2,shuffle=False,num_workers=0)))
                if len(loaded) != 8:
                    raise ValueError('Unexpected native trajectory tuple')
                for i,start in enumerate(starts):
                    history = [max(0,start-1), start]
                    torch.testing.assert_close(loaded[0][i],frames[history],rtol=0,atol=0)
                    torch.testing.assert_close(loaded[1][i],torch.tensor([start==0,False]),rtol=0,atol=0)
                    valid = min(10,n-1-start)
                    torch.testing.assert_close(loaded[2][i,:valid],normalized[start:start+valid].float(),rtol=0,atol=0)
                    torch.testing.assert_close(loaded[3][i].bool(),torch.arange(10)<valid,rtol=0,atol=0)
                    assert not loaded[2][i,valid:].any()
                    torch.testing.assert_close(loaded[4][i],frames[[start+5]],rtol=0,atol=0)
                    assert loaded[5][i].all()
                    identities.append(dict(source=source,episode_id=contract['episode_id'],start=start,
                        history_steps=history,future_step=start+5,valid_actions=valid))
                batches.append(loaded)
        finally:
            runtime.close()
    combined = [torch.cat([x,y]).to(device) for x,y in zip(*batches)]
    def normalize(pixels):
        return (pixels.float()/255-_IMG_MEAN.to(device))/_IMG_STD.to(device)
    batch = dict(images=normalize(combined[0]).unsqueeze(1), history_pad=combined[1],
        actions=combined[2], action_valid=combined[3], future_images=normalize(combined[4]).unsqueeze(1),
        future_valid=combined[5], auxiliary_target=torch.full((4,12),float('nan'),device=device),
        auxiliary_valid=torch.ones(4,12,dtype=torch.bool,device=device))
    noise = torch.randn(4,10,7,generator=torch.Generator().manual_seed(20261027)).to(device)
    with torch.no_grad():
        visual = native.encode(batch['images'].reshape(-1,3,202,202)).reshape(4,2,-1)
        expected = native.predict_actions(visual,batch['history_pad'],action_noise=noise.clone())
        before_rng = torch.get_rng_state().clone()
        before_cuda = torch.cuda.get_rng_state().clone() if device == 'cuda' else None
        with capture_representations(wrapper) as captured:
            actual = wrapper.predict_actions(batch['images'],batch['history_pad'],action_noise=noise.clone())
        torch.testing.assert_close(actual,expected,rtol=0,atol=0)
        assert torch.equal(before_rng,torch.get_rng_state())
        if before_cuda is not None: assert torch.equal(before_cuda,torch.cuda.get_rng_state())
        needed = {'trunk','kp_conv','preprojector','latent'} | {f'transformer_{i}' for i in range(len(native.blocks))}
        assert needed <= set(captured) and all(torch.isfinite(x).all() for x in captured.values())
        assert not any(m._forward_hooks or m._forward_pre_hooks for m in wrapper.modules())
        repeat = wrapper.predict_actions(batch['images'],batch['history_pad'],action_noise=noise.clone())
        torch.testing.assert_close(repeat,actual,rtol=0,atol=0)
    write_new(output/'features.json', dict(status='passed', shapes={k:list(v.shape) for k,v in captured.items()},
        conditioning='deployment_fixed_noise', transformer_capture='last solver invocation',
        hooked_actions_exact=True, source_actions_exact=True, rng_unchanged=True, hooks_removed=True,
        identities=identities, native_tuple_length=8))
    parameters = list(wrapper.native.parameters())
    sigreg = SIGReg().to(device)
    gradients = []
    # Same RNG and loss, with and without capture, and NaN disabled auxiliary targets.
    for capture in (False,True):
        from contextlib import nullcontext
        torch.manual_seed(20261027)
        with capture_representations(wrapper) if capture else nullcontext():
            loss, terms = wrapper.loss_terms(batch,sigreg=sigreg,auxiliary_weight=0.)
        values = torch.autograd.grad(loss, parameters,allow_unused=True)
        gradient_summary(values)
        gradients.append(values)
    for a,b in zip(*gradients):
        assert (a is None) == (b is None)
        if a is not None: torch.testing.assert_close(a,b,rtol=0,atol=0)
    component = {}
    for name, selection in [('ordinary',slice(0,2)),('corrective',slice(2,4))]:
        part = {k:v[selection] for k,v in batch.items()}
        torch.manual_seed(20261027)
        _, terms = wrapper.loss_terms(part,sigreg=None,weights=dict(action=1.,world=1.,regularization=0.))
        component[name] = gradient_summary(torch.autograd.grad(terms['action'],parameters,allow_unused=True))
    assert all(p.grad is None for p in wrapper.parameters())
    assert state_hash(native.state_dict()) == source_hash
    assert state_hash(wrapper.state_dict()) == wrapper_hash
    write_new(output/'gradients.json',dict(status='passed', hooked_gradients_exact=True,
        disabled_auxiliary_nan_bypassed=True, nonzero_action_gradients=component,
        source_and_wrapper_state_unchanged=True, policy_optimizer_updates=0))
    return dict(status='passed_local_native_preflight', device=device,
        hardware=torch.cuda.get_device_name() if device=='cuda' else 'CPU', torch_version=torch.__version__,
        cuda_version=torch.version.cuda, policy_optimizer_updates=0, simulator_actions=1,
        scored_rollouts=0, probe_fits=0, cloud_jobs=0, limitations=contract['limitations'])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage',choices=['prepare','fetch','run'])
    parser.add_argument('--contract',type=Path,required=True)
    parser.add_argument('--assets',type=Path)
    parser.add_argument('--dataset',type=Path)
    parser.add_argument('--output',type=Path)
    parser.add_argument('--device',choices=['cpu','cuda'],default='cuda')
    args = parser.parse_args()
    if args.stage == 'prepare':
        write_new(args.contract,prepare_contract(ROOT)); return
    contract = json.loads(args.contract.read_text()); verify_contract(contract,ROOT)
    if args.assets is None: parser.error('--assets is required')
    if args.stage == 'fetch': fetch(contract,args.assets); return
    if args.output is None or args.dataset is None: parser.error('--output and --dataset are required')
    args.output.mkdir(parents=True,exist_ok=False)
    started = time.monotonic()
    write_new(args.output/'invocation.json',dict(created_at=utc_now(),contract=contract,
        contract_sha256=file_sha256(args.contract), sources={p:file_sha256(ROOT/p) for p in (
            'scripts/rich/research_preflight.py','lewam/rich_supervision/research_preflight.py',
            'lewam/rich_supervision/research_models.py','lewam/rich_supervision/research_program.py')}))
    try:
        # Local wall-clock deadline; preserve partial receipts on timeout/failure.
        import signal
        def timeout(signum, frame): raise TimeoutError('Local native preflight deadline')
        signal.signal(signal.SIGALRM,timeout); signal.alarm(contract['maximum_execution_seconds'])
        result = run(contract,args.assets,args.dataset,args.output,args.device)
    except Exception as exc:
        write_new(args.output/'failure.json',dict(status='failed_local_preflight',created_at=utc_now(),
            error=f'{type(exc).__name__}: {exc}',seconds=time.monotonic()-started,cloud_jobs=0,
            simulator_actions='inspect simulator receipt; bounded by one', automatic_next_stage=False))
        raise
    finally:
        signal.alarm(0)
    files = {p.name:file_sha256(p) for p in args.output.iterdir() if p.is_file()}
    # Readback is local persistent storage only, not a cloud durability claim.
    if any(file_sha256(args.output/name) != sha for name,sha in files.items()):
        raise ValueError('Local readback mismatch')
    write_new(args.output/'summary.json',dict(result,created_at=utc_now(),seconds=time.monotonic()-started,
        files=files,local_readback_verified=True,automatic_next_stage=False))
    print(json.dumps(result))


if __name__ == '__main__': main()
