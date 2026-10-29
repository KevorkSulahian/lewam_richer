"""Single-use local saved-TRAIN integration/profile; no updates or simulator steps."""
from pathlib import Path
import os, sys, json, time, signal
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import numpy as np
from scripts.rich.research_program import write_new
from lewam.rich_supervision.provenance import file_sha256
BASE = ROOT.parent/'artifacts/research_v2'
OUT = BASE/'action_history_native_v1'


def run():
    import h5py, torch
    from types import SimpleNamespace
    from lewam.rich_supervision.action_history_data import ActionHistoryDataset
    from lewam.rich_supervision.action_history_model import ActionHistoryLeWAM
    from lewam.rich_supervision.action_history_policy import ActionHistoryPolicy
    from lewam.rich_supervision.executed_action_history import recorded_action_history
    from lewam.rich_supervision.component_gradients import select_windows
    from lewam.rich_supervision.research_program import resolve_config
    from lewam.rich_supervision.reproducibility import state_hash
    from lewam.rich_supervision.square_runtime import SquareRuntime
    from lewam.train.datasets import TrajectoryDataset
    from lewam.train.utils import _IMG_MEAN, _IMG_STD
    from lewam.models.module import SIGReg
    torch.set_num_threads(4); torch.set_num_interop_threads(4)
    torch.manual_seed(20261029); torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    contract = json.loads((BASE/'information_cache_contract_v1.json').read_text())
    assets = BASE/'information_cache_inputs_v1'
    for name in ('lewam_config.json', 'lewam_best.pt'):
        assert file_sha256(assets/name) == contract['assets'][name]['sha256']
    cfg = json.loads((assets/'lewam_config.json').read_text())
    model = ActionHistoryLeWAM(resolve_config(cfg, {'id':'history_native'}), 7).cuda().eval()
    model.native.load_state_dict(torch.load(assets/'lewam_best.pt', map_location='cpu', weights_only=True), strict=True)
    model.native.encoder.crop_size = None
    before = state_hash(model.state_dict())
    pairs = select_windows(contract)
    selected = [pairs[0], pairs[12]]
    mean, std = np.array(cfg['action_mean'], np.float32), np.array(cfg['action_std'], np.float32)
    dataset = ROOT.parent/'artifacts/square/source/demo_v15.hdf5'
    assert file_sha256(dataset) == contract['dataset_sha256']
    rows, provenance, inventory = [], [], []
    with h5py.File(dataset, 'r') as h5:
        # Fit-only population inventory: no audit or development outcomes read.
        fit = set(contract['split']['partitions']['fit'])
        for episode in sorted(fit):
            inventory.append(dict(source='ordinary', episode_id=episode,
                starts=len(h5['data'][episode]['actions'])-1))
        for case, meta in sorted(contract['corrections'].items()):
            if meta['episode_id'] not in fit:
                continue
            path = assets/(case+'.npz')
            assert file_sha256(path) == meta['trace_sha256']
            with np.load(path) as trace:
                count = len(trace['actions'])
            inventory.append(dict(source='corrective', case_id=case, episode_id=meta['episode_id'],
                first_start=meta['takeover_step'], last_start_exclusive=count,
                starts=count-meta['takeover_step'], trace_sha256=meta['trace_sha256'],
                joint_success=meta['joint_success']))
        runtime = SquareRuntime(json.loads(h5['data'].attrs['env_args']))
        try:
            for pair in selected:
                for source in ('ordinary', 'corrective'):
                    row = pair[source]; start = row['step']
                    assert row['partition'] == 'fit' and row['episode_id'] in fit
                    demo = h5['data'][row['episode_id']]
                    runtime.reset(demo.attrs['model_file'], demo['states'][0])
                    if source == 'ordinary':
                        actions, states = np.asarray(demo['actions']), np.asarray(demo['states'])
                        pixels = None
                    else:
                        meta = contract['corrections'][row['case_id']]
                        assert start >= meta['takeover_step']
                        with np.load(assets/(row['case_id']+'.npz')) as trace:
                            actions = np.concatenate([trace['actions'], np.zeros((1,7), np.float32)])
                            states = np.concatenate([trace['states'], trace['post_states'][-1:]])
                            pixels = trace['pixels']
                    frames = {}
                    for step in [max(0,start-1), start, start+5]:
                        if pixels is None:
                            runtime.restore(states[step]); image = runtime.image()
                        else:
                            image = pixels[step]
                        frames[step] = torch.from_numpy(np.ascontiguousarray(image[11:213,11:213])).permute(2,0,1)
                    class Frames:
                        def __getitem__(self, indices):
                            return torch.stack([frames[int(i)] for i in indices])
                    normalized = torch.tensor((actions-mean)/std).half()
                    native = TrajectoryDataset(Frames(), normalized, torch.tensor([start]), torch.tensor([0]),
                        torch.tensor([len(actions)-1-start]), torch.tensor([0]), 2,1,10,1,5,'none',10)
                    item = ActionHistoryDataset(native, actions, mean, std)[0]
                    reference = recorded_action_history(actions, start, mean, std, 2)
                    for actual, expected in zip(item['executed_history'], reference):
                        np.testing.assert_array_equal(actual.numpy(), expected)
                    # Source tuple and actual current/future frame timing are unchanged.
                    for actual, expected in zip(item['native'], native[0]):
                        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
                    rows.append(item)
                    provenance.append(row)
                    # Real recorded prefix -> native policy's conditioning path.
                    policy = ActionHistoryPolicy(model, cfg, frameskip=5, action_dim=7, num_exec_actions=2, flow_seed=123)
                    policy.set_env(SimpleNamespace(num_envs=1, action_space=SimpleNamespace(shape=(1,7))))
                    for step in range(start): policy.executed.record_executed(0,step,actions[step])
                    policy._step[0] = start
                    images = item['native'][0].cuda().float()[None,None]/255
                    images = (images-_IMG_MEAN.cuda())/_IMG_STD.cuda()
                    pad = item['native'][1].cuda()[None]
                    with torch.no_grad():
                        history = model.encode_images(images).flatten(1,2)
                        predicted = policy._propose({}, [0], history, pad)
                        expected = model.predict_actions(images,pad,
                            executed_history=tuple(x.cuda()[None] for x in item['executed_history']),
                            generator=torch.Generator(device='cuda').manual_seed(123))[:,:2]
                        torch.testing.assert_close(predicted,expected,rtol=0,atol=0)
                    del policy
        finally:
            runtime.close()
    stacked = [torch.stack([r['native'][i] for r in rows]).cuda() for i in range(8)]
    norm = lambda x: (x.float()/255-_IMG_MEAN.cuda())/_IMG_STD.cuda()
    batch = dict(images=norm(stacked[0])[:,None], history_pad=stacked[1], actions=stacked[2],
        action_valid=stacked[3], future_images=norm(stacked[4])[:,None], future_valid=stacked[5],
        executed_history=tuple(torch.stack([r['executed_history'][i] for r in rows]).cuda() for i in range(2)))
    sigreg = SIGReg().cuda(); timings = []
    torch.cuda.reset_peak_memory_stats()
    for iteration in range(4):
        model.zero_grad(set_to_none=True)
        torch.cuda.synchronize(); tick = time.monotonic()
        torch.manual_seed(20261029)
        loss, _ = model.loss_terms(batch,sigreg=sigreg)
        loss.backward(); torch.cuda.synchronize()
        timings.append(time.monotonic()-tick)
        assert torch.isfinite(loss) and model.action_projection.weight.grad.abs().sum() > 0
    peak = torch.cuda.max_memory_allocated()
    model.zero_grad(set_to_none=True)
    assert state_hash(model.state_dict()) == before
    write_new(OUT/'inventory.json', inventory)
    write_new(OUT/'results.json',dict(status='passed_saved_train_history_preflight', rows=provenance,
        indexed_reference_parity=True,native_tuple_unchanged=True,recorded_prefix_policy_parity=True,
        initial_final_state_sha256=before, backward_repetitions=4, warmup_iterations=1,
        seconds=timings, steady_median_seconds=float(np.median(timings[1:])),
        peak_allocated_bytes=peak, gpu=torch.cuda.get_device_name(), batch_size=4,
        policy_updates=0,simulator_actions=0,cloud_jobs=0,
        limitations=['Saved-state rendering and recorded-command replay, not closed-loop simulator evaluation',
            'Eval-mode backward profile excludes optimizer state, data loading, augmentation, checkpoint I/O and rollout cost',
            'No task-success inference or paid cost estimate']))


if __name__ == '__main__':
    OUT.mkdir(exist_ok=False)
    sources = ['scripts/rich/preflight_action_history.py','lewam/rich_supervision/action_history_data.py',
        'lewam/rich_supervision/action_history_policy.py','lewam/rich_supervision/action_history_model.py',
        'lewam/rich_supervision/executed_action_history.py','lewam/rich_supervision/research_models.py']
    write_new(OUT/'contract.json',dict(maximum_seconds=600, policy_updates=0,simulator_actions=0,
        cloud_jobs=0, sources={p:file_sha256(ROOT/p) for p in sources}))
    def timeout(*_): raise TimeoutError('600-second local scope exhausted')
    signal.signal(signal.SIGALRM,timeout); signal.alarm(600)
    try:
        run()
    except Exception as exc:
        write_new(OUT/'failure.json',dict(error=f'{type(exc).__name__}: {exc}'))
        raise
    finally:
        signal.alarm(0)
